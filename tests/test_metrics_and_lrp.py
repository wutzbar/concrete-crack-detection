import json
import sys
import unittest
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crack_ordering.lrp import detach_squeeze_excitation_gates
from crack_ordering.model import build_mobilenet_v3

METRICS_DIR = ROOT / "outputs" / "metrics"


class MetricsAndLRPTest(unittest.TestCase):
    def test_all_nine_regime_folders_exist(self):
        expected = [
            "multiseed",
            "order_wall_pavement_deck",
            "order_deck_pavement_wall",
            "order_uncracked_first",
            "order_cracked_first",
            "balanced_baseline_random",
            "balanced_order_cracked_first",
            "balanced_order_uncracked_first",
            "balanced_order_cracked_first_no_decay",
        ]
        for folder in expected:
            p = METRICS_DIR / folder
            self.assertTrue(p.is_dir(), f"Missing metrics folder: {folder}")
            jsons = list(p.glob("*_summary.json"))
            self.assertEqual(len(jsons), 5, f"Expected 5 seed summaries in {folder}")

    def test_headline_master_summary_values(self):
        df = pd.read_csv(METRICS_DIR / "all_experiments" / "all_experiments_summary.csv")
        by_id = df.set_index("experiment_id")
        self.assertAlmostEqual(float(by_id.loc["03_baseline_random", "weighted_f1_pct_mean"]), 93.83, delta=0.05)
        self.assertAlmostEqual(float(by_id.loc["06_order_wall_pavement_deck", "weighted_f1_pct_mean"]), 92.08, delta=0.05)

        with open(METRICS_DIR / "surface_eval" / "surface_eval_dpw_summary.json", encoding="utf-8") as f:
            dpw = json.load(f)
        self.assertIn("per_seed", dpw)

    def test_detached_se_gates_preserve_forward_logits(self):
        model = build_mobilenet_v3().eval()
        x = torch.randn(2, 3, 256, 256)
        with torch.no_grad():
            ref = model(x)
        patched = detach_squeeze_excitation_gates(model)
        self.assertEqual(patched, 8)
        with torch.no_grad():
            out = model(x)
        self.assertLess((out - ref).abs().max().item(), 1e-6)


if __name__ == "__main__":
    unittest.main()
