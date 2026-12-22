"""E3 design and validation tests; no Redis or cloud access required."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from coordinator import conditions, FACTORIAL_PATHS
from analysis.factorial import ENGINE, contrasts, validate_records, summarize


class FactorialTest(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(len(FACTORIAL_PATHS), 4)
        for rep in range(10):
            c, _ = conditions("E3", rep)
            self.assertEqual(len(c), 12)
            self.assertEqual(len({(x["placement"], x["W"]) for x in c}), 12)
            self.assertTrue(all(x["K"] == 100 and x["C"] == 1 for x in c))
        self.assertEqual([len(conditions(x, 0)[0]) for x in ("E1", "E2a", "E2b")], [24, 4, 2])

    def test_contrasts(self):
        c = contrasts(9, 7, 4, 6)
        self.assertEqual(c["narrow_separate"], 2)
        self.assertEqual(c["fuse_full"], 3)
        self.assertEqual(c["interaction"], 0)
        self.assertEqual(c["priority"], -1)
        self.assertEqual(contrasts(10, 7, 4, 8)["interaction"], -1)

    def records(self):
        req, finals = [], []
        for i, path in enumerate(FACTORIAL_PATHS):
            for seq in range(4):
                req.append(dict(path=ENGINE[path], seq=seq, proc_id=0, ok=True,
                                stream=seq%2, input_row=seq+10, prediction=seq%2,
                                stage2_fired=False, path_order=i, t_total_ns=100,
                                t_state_ns=20, t_infer_ns=70))
            for stream in range(2):
                finals.append(dict(path=path, stream=stream, list_len=10,
                                   list_sha256=str(stream), ref_sha256=str(stream),
                                   ref_match=True))
        return pd.DataFrame(req), pd.DataFrame(finals)

    def test_integrity(self):
        q, f = self.records()
        self.assertEqual(len(validate_records(q, f, 4, 10, 2, FACTORIAL_PATHS)), 4)
        for invalid in (
            q.iloc[:-1],
            q.assign(prediction=[99]+q.prediction.tolist()[1:]),
            pd.concat([q.iloc[:-1], q.iloc[[0]]]),
            q.assign(ok=False),
        ):
            with self.assertRaises(ValueError):
                validate_records(invalid, f, 4, 10, 2, FACTORIAL_PATHS)
        with self.assertRaises(ValueError):
            validate_records(q, f.iloc[:-1], 4, 10, 2, FACTORIAL_PATHS)
        with self.assertRaises(ValueError):
            validate_records(q, f.assign(ref_match=False), 4, 10, 2, FACTORIAL_PATHS)

    def test_bootstrap(self):
        d = pd.DataFrame(dict(placement=["L0"]*3, repeat=[0,1,2], v=[1.,1.,1.]))
        s = summarize(d, ["placement"], ["v"])
        self.assertEqual(s.loc[0,"mean_ms"], 1)
        self.assertEqual(s.loc[0,"ci_low_ms"], 1)
        self.assertEqual(s.loc[0,"positive"], 3)


if __name__ == "__main__":
    unittest.main()
