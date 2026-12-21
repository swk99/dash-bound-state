"""B3/B4 must keep the same Redis list as A/B1 and give the same prediction.
Run from experiments/fgcs_distributed: python -m unittest discover -s tests"""
import os
import sys
import unittest

import fakeredis
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))  # repo root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from engine import ProposedStatefulEngine, RedisFetchBaselineEngine  # noqa: E402
from engines_ext import FusedLuaEngine, LatestFetchEngine  # noqa: E402


class StubWrapper:
    """Deterministic stand-in for DASHModelWrapper: prediction depends on the input vector."""
    model_type = "XGBoost"
    lookback_w = 5

    def predict_hierarchical_timed(self, x, tau=None, force_stage2=False):
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        return int(x.sum() > 0), 0.5, None, 0.0, 0.0


class TestPaths(unittest.TestCase):
    def setUp(self):
        self.r = fakeredis.FakeRedis()
        self.w = StubWrapper()
        self.X = np.random.default_rng(1).normal(size=(40, 6)).astype(np.float32)

    def run_engine(self, cls, sym):
        e = cls(self.w, self.r)
        preds = [e.process_tick(sym, x)["yhat"] for x in self.X]
        return preds, self.r.lrange(f"dash:state:{sym}", 0, -1)

    def test_same_state_and_predictions(self):
        ref_p, ref_l = self.run_engine(ProposedStatefulEngine, "A")
        for cls, sym in [(RedisFetchBaselineEngine, "B1"), (LatestFetchEngine, "B3"), (FusedLuaEngine, "B4")]:
            p, lst = self.run_engine(cls, sym)
            self.assertEqual(p, ref_p, cls.__name__)
            self.assertEqual(lst, ref_l, cls.__name__)
        self.assertEqual(len(ref_l), self.w.lookback_w)
        self.assertEqual(ref_l[0], self.X[-1].tobytes())

    def test_fused_returns_newest(self):
        e = FusedLuaEngine(self.w, self.r)
        out = e.process_tick("x", self.X[0])
        self.assertEqual(out["engine"], "B4_FusedLua")
        self.assertGreaterEqual(out["A_ms"], 0)

    def test_lstm_rejected(self):
        w = StubWrapper()
        w.model_type = "LSTM"
        with self.assertRaises(ValueError):
            LatestFetchEngine(w, self.r)


if __name__ == "__main__":
    unittest.main()
