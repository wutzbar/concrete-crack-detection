import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crack_ordering.samplers import REGIMES, ExplicitOrderSampler, build_epoch_order


def _make_df():
    rows = []
    sid = 0
    for surf in ("D", "P", "W"):
        for label in (0, 1):
            for _ in range(10):
                rows.append({"sample_id": sid, "surface": surf, "label": label})
                sid += 1
    return pd.DataFrame(rows)


class SamplersTest(unittest.TestCase):
    def setUp(self):
        self.df = _make_df()

    def test_all_regimes_produce_full_permutations(self):
        expected = set(range(len(self.df)))
        for name in REGIMES:
            order = build_epoch_order(self.df, name, seed=42, epoch=1)
            self.assertEqual(len(order), len(self.df))
            self.assertEqual(set(order), expected)

    def test_class_block_boundaries(self):
        for name, first_cls, second_cls in (
            ("class_u_to_c", 1, 0),
            ("class_c_to_u", 0, 1),
            ("balanced_c_to_u_no_decay", 0, 1),
        ):
            order = build_epoch_order(self.df, name, seed=42, epoch=2)
            labels = [int(self.df.iloc[i]["label"]) for i in order]
            mid = len(self.df) // 2
            self.assertTrue(all(lbl == first_cls for lbl in labels[:mid]))
            self.assertTrue(all(lbl == second_cls for lbl in labels[mid:]))

    def test_surface_block_boundaries(self):
        for name, seq in (("surface_wpd", ("W", "P", "D")), ("surface_dpw", ("D", "P", "W"))):
            order = build_epoch_order(self.df, name, seed=42, epoch=1)
            surfs = [self.df.iloc[i]["surface"] for i in order]
            self.assertEqual(surfs[:20], [seq[0]] * 20)
            self.assertEqual(surfs[20:40], [seq[1]] * 20)
            self.assertEqual(surfs[40:], [seq[2]] * 20)

    def test_sampler_determinism_and_epoch_change(self):
        s1 = ExplicitOrderSampler(self.df, "random_full", seed=314)
        s2 = ExplicitOrderSampler(self.df, "random_full", seed=314)
        s1.set_epoch(4)
        s2.set_epoch(4)
        self.assertEqual(list(s1), list(s2))
        s2.set_epoch(5)
        self.assertNotEqual(list(s1), list(s2))


if __name__ == "__main__":
    unittest.main()
