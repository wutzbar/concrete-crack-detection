import argparse
import os
import sys
from pathlib import Path

# Must be set before importing torch for deterministic cuBLAS reductions.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from crack_ordering import (
    OFFICIAL_SEEDS,
    REGIMES,
    SPLIT_SEED,
    build_balanced_six_cell_split,
    build_stratified_splits,
    scan_sdnet2018,
)
from crack_ordering.dataset import save_splits_atomic
from crack_ordering.train import train_one_seed


def ensure_splits(data_root, splits_dir):
    splits_path = Path(splits_dir)
    needed = ["train.csv", "val.csv", "test.csv", "train_balanced.csv"]
    if all((splits_path / f).is_file() for f in needed):
        return
    df = scan_sdnet2018(data_root)
    train_df, val_df, test_df = build_stratified_splits(df, seed=SPLIT_SEED)
    bal_df = build_balanced_six_cell_split(train_df, seed=SPLIT_SEED)
    save_splits_atomic(splits_path, train_df, val_df, test_df, bal_df)


def parse_args():
    p = argparse.ArgumentParser(description="Train MobileNetV3-Large under a within-epoch ordering regime.")
    p.add_argument(
        "--regime",
        default="random_full",
        choices=list(REGIMES.keys()) + ["all"],
        help="Ordering regime to run (or 'all' for all 9 regimes).",
    )
    p.add_argument("--seeds", type=int, nargs="+", default=OFFICIAL_SEEDS)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--data-root", type=Path, default=ROOT / "data" / "SDNET2018")
    p.add_argument("--splits-dir", type=Path, default=ROOT / "outputs" / "splits")
    p.add_argument("--init-dir", type=Path, default=ROOT / "outputs" / "checkpoints" / "init_weights")
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "runs")
    return p.parse_args()


def main():
    args = parse_args()
    ensure_splits(args.data_root, args.splits_dir)

    val_df = pd.read_csv(args.splits_dir / "val.csv")
    test_df = pd.read_csv(args.splits_dir / "test.csv")
    regimes = list(REGIMES.keys()) if args.regime == "all" else [args.regime]

    for regime in regimes:
        train_file = "train_balanced.csv" if REGIMES[regime]["balanced"] else "train.csv"
        train_df = pd.read_csv(args.splits_dir / train_file)
        run_dir = args.out_dir / regime
        for seed in args.seeds:
            print(f"Running {regime} | seed={seed} | epochs={args.epochs}")
            res = train_one_seed(
                regime_name=regime,
                seed=seed,
                train_df=train_df,
                val_df=val_df,
                test_df=test_df,
                data_root=args.data_root,
                out_dir=run_dir,
                init_dir=args.init_dir,
                epochs=args.epochs,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
            )
            tm = res["test_metrics"]
            print(
                f"Done {regime} seed={seed}: best_epoch={res['best_epoch']} "
                f"WF1={tm['weighted_f1_pct']:.2f}% CrF1={tm['per_class']['cracked']['f1_pct']:.2f}% "
                f"AUC={tm['roc_auc']:.4f}"
            )


if __name__ == "__main__":
    main()
