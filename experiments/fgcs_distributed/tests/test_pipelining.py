"""E4 design, validation and single-round-trip tests.

Matrix, contrast and validation tests need no Redis. The engine tests need a disposable
Redis server: set DASH_TEST_REDIS=host:port, otherwise they are skipped. They use their
own keys under dash:state:e4test and delete them afterwards.
"""
import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3]))
sys.path.insert(0, str(HERE.parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis.pipelining import ENGINE, contrasts, validate_records  # noqa: E402
from coordinator import BLOCK_PATHS, PIPELINE_PATHS, conditions  # noqa: E402


class DesignTest(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(set(PIPELINE_PATHS), set(ENGINE))
        for rep in range(10):
            c, _ = conditions("E4", rep)
            self.assertEqual({(x["placement"], x["W"]) for x in c},
                             {(p, w) for p in ("L0", "L1", "L2") for w in (30, 120)})
            self.assertEqual(len(c), 6)
            self.assertTrue(all(x["K"] == 100 and x["C"] == 1 for x in c))

    def test_earlier_blocks_unchanged(self):
        self.assertEqual(BLOCK_PATHS["E3"], ["B1", "B3", "B4", "B5"])
        self.assertEqual([len(conditions(x, 0)[0]) for x in ("E1", "E2a", "E2b", "E3")], [24, 4, 2, 12])
        c, rng = conditions("E3", 0)  # first run of the archived E3 campaign
        self.assertEqual((c[0]["placement"], c[0]["W"]), ("L1", 60))

    def test_contrasts(self):
        c = contrasts(dict(B1=9, B3=7, B4=4, B5=6, B6=5, B7=7))
        self.assertEqual((c["pipe_minus_lua_latest"], c["pipe_minus_lua_full"]), (1, 1))
        self.assertEqual((c["pipe_saves_latest"], c["pipe_saves_full"]), (2, 2))
        self.assertEqual((c["priority_pipe"], c["interaction_pipe"]), (0, 0))

    def test_validation_rejects_bad_records(self):
        req, fin = [], []
        for i, p in enumerate(PIPELINE_PATHS):
            req += [dict(path=ENGINE[p], seq=s, proc_id=0, ok=True, stream=s % 2, input_row=s, prediction=s % 2,
                         stage2_fired=False, path_order=i, t_total_ns=100, t_state_ns=20, t_infer_ns=70) for s in range(4)]
            fin += [dict(path=p, stream=s, list_len=30, list_sha256=str(s), ref_sha256=str(s), ref_match=True) for s in range(2)]
        q, f = pd.DataFrame(req), pd.DataFrame(fin)
        validate_records(q, f, 4, 30, 2, PIPELINE_PATHS)
        for bad_q, bad_f in ((q.iloc[:-1], f), (q.assign(ok=False), f), (q, f.iloc[:-1]), (q, f.assign(ref_match=False)),
                             (q.assign(prediction=[9] + q.prediction.tolist()[1:]), f)):
            with self.assertRaises(ValueError):
                validate_records(bad_q, bad_f, 4, 30, 2, PIPELINE_PATHS)


@unittest.skipUnless(os.environ.get("DASH_TEST_REDIS"), "set DASH_TEST_REDIS=host:port")
class EngineTest(unittest.TestCase):
    class Stub:
        model_type, lookback_w = "XGBoost", 5

        def predict_hierarchical_timed(self, x, tau=None, force_stage2=False):
            x = np.asarray(x, dtype=np.float32).reshape(-1)
            return int(x.sum() > 0), 0.5, None, 0.0, 0.0

    def setUp(self):
        import redis
        from engine import RedisFetchBaselineEngine
        import engines_ext as x
        host, port = os.environ["DASH_TEST_REDIS"].rsplit(":", 1)
        self.r = redis.Redis(host=host, port=int(port))
        self.w = self.Stub()
        self.X = np.random.default_rng(1).normal(size=(130, 6)).astype(np.float32)
        self.cls = {"B1": RedisFetchBaselineEngine, "B3": x.LatestFetchEngine, "B4": x.FusedLuaEngine,
                    "B5": x.FusedWindowEngine, "B6": x.PipelinedLatestEngine, "B7": x.PipelinedWindowEngine}
        self.addCleanup(self.clean)
        self.clean()

    def clean(self):
        keys = list(self.r.scan_iter("dash:state:e4test:*"))
        if keys:
            self.r.delete(*keys)

    def test_state_and_prediction_after_every_tick(self):
        for w in (1, 5, 30, 120):
            self.w.lookback_w = w
            self.clean()
            eng = {p: c(self.w, self.r) for p, c in self.cls.items()}
            for i, x in enumerate(self.X):
                out = {p: e.process_tick(f"e4test:{p}", x) for p, e in eng.items()}
                self.assertEqual(len({o["yhat"] for o in out.values()}), 1)
                want = [v.tobytes() for v in self.X[max(0, i - w + 1):i + 1][::-1]]
                for p in eng:
                    self.assertEqual(self.r.lrange(f"dash:state:e4test:{p}", 0, -1), want, p)

    def test_round_trips(self):
        """Count socket writes per tick on the client: 2 for B1/B3, 1 for B4-B7."""
        from redis.connection import Connection
        sends, orig = [], Connection.send_packed_command

        def spy(conn, command, *a, **k):
            sends.append(len(command) if isinstance(command, list) else 1)
            return orig(conn, command, *a, **k)

        self.w.lookback_w = 30
        for p, n in {"B1": 2, "B3": 2, "B4": 1, "B5": 1, "B6": 1, "B7": 1}.items():
            e = self.cls[p](self.w, self.r)
            e.process_tick(f"e4test:{p}", self.X[0])  # connection and script cache are warm afterwards
            Connection.send_packed_command = spy
            try:
                sends.clear()
                for x in self.X[1:11]:
                    e.process_tick(f"e4test:{p}", x)
            finally:
                Connection.send_packed_command = orig
            self.assertEqual(len(sends), 10 * n, f"{p}: {len(sends)} sends")
            self.assertTrue(all(c == 1 for c in sends), f"{p}: command split over several packets")

    def test_command_error_is_raised(self):
        e = self.cls["B6"](self.w, self.r)
        self.r.set("dash:state:e4test:wrong", "x")
        with self.assertRaises(Exception):
            e.process_tick("e4test:wrong", self.X[0])


if __name__ == "__main__":
    unittest.main()
