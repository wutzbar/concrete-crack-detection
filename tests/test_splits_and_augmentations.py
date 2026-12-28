import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crack_ordering.dataset import (
    SDNETDataset,
    build_balanced_six_cell_split,
    build_stratified_splits,
    make_train_transform,
)


def _make_synthetic_df(n_per_cell=30):
    rows = []
    sid = 0
    for surf in ("D", "P", "W"):
        for label in (0, 1):
            count = n_per_cell if label == 0 else n_per_cell * 2
            for k in range(count):
                rows.append({
                    "sample_id": sid,
                    "rel_path": f"{surf}/{label}_{k}.png",
                    "label": label,
                    "surface": surf,
                    "stratum": f"{surf}_{label}",
                })
                sid += 1
    return pd.DataFrame(rows)


class SplitsAndAugmentationsTest(unittest.TestCase):
    def test_stratified_splits_are_disjoint(self):
        df = _make_synthetic_df()
        tr, va, te = build_stratified_splits(df, seed=42)
        self.assertEqual(len(tr) + len(va) + len(te), len(df))
        s_tr, s_va, s_te = set(tr["sample_id"]), set(va["sample_id"]), set(te["sample_id"])
        self.assertTrue(s_tr.isdisjoint(s_va))
        self.assertTrue(s_tr.isdisjoint(s_te))
        self.assertTrue(s_va.isdisjoint(s_te))

    def test_balanced_six_cell_split_has_equal_cells(self):
        df = _make_synthetic_df(n_per_cell=25)
        tr, _, _ = build_stratified_splits(df, seed=42)
        bal = build_balanced_six_cell_split(tr, seed=42)
        counts = bal.groupby(["surface", "label"]).size()
        self.assertEqual(len(counts), 6)
        self.assertEqual(counts.nunique(), 1)

    def test_augmentations_are_order_independent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            rng = np.random.default_rng(7)
            for sid in range(4):
                rel = f"img_{sid}.png"
                arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
                Image.fromarray(arr).save(root / rel)
                rows.append({"sample_id": sid, "rel_path": rel, "label": sid % 2, "surface": "W"})

            df_a = pd.DataFrame(rows)
            df_b = pd.DataFrame(list(reversed(rows)))

            ds_a = SDNETDataset(df_a, root, transform=make_train_transform(), aug_seed=42)
            ds_b = SDNETDataset(df_b, root, transform=make_train_transform(), aug_seed=42)
            ds_a.set_epoch(3)
            ds_b.set_epoch(3)

            map_a = {int(df_a.iloc[i]["sample_id"]): ds_a[i][0] for i in range(len(df_a))}
            map_b = {int(df_b.iloc[i]["sample_id"]): ds_b[i][0] for i in range(len(df_b))}
            for sid in map_a:
                self.assertTrue(torch.equal(map_a[sid], map_b[sid]))


if __name__ == "__main__":
    unittest.main()
