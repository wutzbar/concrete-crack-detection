# The Impact of Within-Epoch Batch Ordering on Classification and Attribution in Concrete Crack Detection

Code, Colab notebooks, verified metrics, and figure scripts for the paper **The Impact of Within-Epoch Batch Ordering on Classification and Attribution in Concrete Crack Detection** (Steffen Gärtner, Hochschule RheinMain).

## Overview

When training images are collected sequentially by site, structural asset, or class label and fed to a neural network without full shuffling, mini-batch order inside each epoch changes both final generalization and pixel-level explanations. This repository isolates within-epoch data ordering on the **SDNET2018** concrete crack dataset (`56,092` RGB patches across Bridge Decks, Pavements, and Walls) using **45 MobileNetV3-Large** models trained from scratch across **9 five-seed regimes** (`SEEDS = [42, 0, 314, 3407, 180698]`).

Across paired runs, dataset splits (`SPLIT_SEED = 42`), initial weights (`init_weights_seed*.pt`), sample-indexed augmentations (`SHA-256(seed, epoch, sample_id)`), and GPU hardware (NVIDIA Tesla T4) are held fixed so that batch sequence is the sole manipulated variable.

![Representative SDNET2018 samples across Bridge Decks, Pavements, and Walls](docs/assets/sdnet2018_samples_strip.png)

## Key Findings

1. **Strict class-block ordering collapses classification to chance.** Ordering batches as Uncracked-then-Cracked (`U -> C`) or Cracked-then-Uncracked (`C -> U`) yields `ROC-AUC` between `0.465` and `0.536` and `Cracked F1 <= 5.3%`. The collapse persists on a 50/50 6-cell balanced split (whose random-order control reaches `90.29%` Weighted F1) and remains unchanged when learning-rate decay is disabled (`Constant LR`).
2. **Surface-block ordering exposes an asymmetric interaction between epoch position and surface vulnerability.** Aggregate Weighted F1 drops only slightly (`92.08%` for `W -> P -> D` and `92.52%` for `D -> P -> W` vs. `93.83%` for random shuffling), but per-surface evaluation reveals strong subgroup forgetting. Moving Walls from first to last recovers `+6.88 pp` in Cracked Recall (`-17.37 pp` to `-10.49 pp`), yet Walls still degrade even when seen last, while Bridge Decks stay invariant regardless of position.
3. **Layer-wise Relevance Propagation (LRP) mirrors the forgetting pattern in pixel space.** Using `zennit 1.0.0` (`EpsilonGammaBox`, `SequentialMergeBatchNorm`, detached `SqueezeExcitation` gates, signed-logit starting relevance), forgotten Wall cracks drop in mean `P(Cracked)` from `0.911` to `0.091`, lose half their relevance magnitude, and show near-zero Spearman rank correlation (`0.076`) with baseline attributions.

![Overview of the nine within-epoch ordering regimes](docs/assets/within_epoch_order_overview.png)

## Verified 5-Seed Results (45 Models)

All models are evaluated on the identical frozen `5,610`-image test split (`849` Cracked, `4,761` Uncracked). Values show **Mean ± Std** (`ddof=1`) across the 5 official seeds.

| Regime | Split (`N_train`) | Weighted F1 (%) | Cracked F1 (%) | ROC-AUC | Log-Loss |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Random Baseline (`random_full`) | Full (`40,385`) | `93.83 ± 0.14` | `78.19 ± 0.54` | `0.943 ± 0.006` | `0.172 ± 0.005` |
| Surface `W -> P -> D` (`surface_wpd`) | Full (`40,385`) | `92.08 ± 0.60` | `71.42 ± 2.27` | `0.905 ± 0.018` | `0.218 ± 0.020` |
| Surface `D -> P -> W` (`surface_dpw`) | Full (`40,385`) | `92.52 ± 0.46` | `73.14 ± 2.10` | `0.920 ± 0.005` | `0.202 ± 0.006` |
| Class `U -> C` (`class_u_to_c`) | Full (`40,385`) | `77.90 ± 0.02` | `0.00 ± 0.00` | `0.536 ± 0.048` | `0.424 ± 0.002` |
| Class `C -> U` (`class_c_to_u`) | Full (`40,385`) | `77.92 ± 0.02` | `0.05 ± 0.11` | `0.512 ± 0.060` | `0.436 ± 0.011` |
| Balanced Random (`balanced_random`) | 50/50 (`8,868`) | `90.29 ± 1.05` | `65.68 ± 6.35` | `0.890 ± 0.032` | `0.274 ± 0.017` |
| Balanced `C -> U` (`balanced_c_to_u`) | 50/50 (`8,868`) | `77.92 ± 0.00` | `0.00 ± 0.00` | `0.509 ± 0.033` | `0.435 ± 0.011` |
| Balanced `U -> C` (`balanced_u_to_c`) | 50/50 (`8,868`) | `63.13 ± 33.07` | `5.26 ± 11.76` | `0.465 ± 0.052` | `0.647 ± 0.076` |
| Balanced `C -> U` No Decay (`balanced_c_to_u_no_decay`) | 50/50 (`8,868`) | `77.92 ± 0.00` | `0.00 ± 0.00` | `0.501 ± 0.020` | `0.427 ± 0.003` |

![Surface x Class 5-seed mean F1 matrices for D -> P -> W and W -> P -> D](docs/assets/surface_f1_matrices.png)

![Five-seed mean LRP attributions on representative forgotten Wall cracks](docs/assets/lrp_wall_forgetting_cases.png)

## Repository Structure

```text
concrete-crack-detection/
├── src/crack_ordering/
│   ├── dataset.py          # SDNET2018 scanning, frozen splits, SHA-256 augmentations
│   ├── samplers.py         # ExplicitOrderSampler and all 9 within-epoch regimes
│   ├── model.py            # MobileNetV3-Large setup, seeding, paired initial weights
│   ├── train.py            # Training loop, sample-weighted loss, per-surface evaluation
│   └── lrp.py              # zennit 1.0.0 LRP with detached SE gates & signed-logit rule
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_train_ordering_experiments.ipynb
│   ├── 03_evaluation_and_figures.ipynb
│   └── 04_lrp_explainability.ipynb
├── scripts/
│   ├── train.py            # CLI runner for all 9 ordering regimes and 5 seeds
│   └── generate_figures.py # Regenerates all paper figures from outputs/metrics/
├── outputs/metrics/        # Stored CSV/JSON results for all 45 models and LRP analyses
├── docs/assets/            # Rendered PNG figures for documentation
└── requirements.txt
```

## Installation

### Local Setup (Python 3.10+)

```bash
git clone https://github.com/wutzbar/concrete-crack-detection.git
cd concrete-crack-detection

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

If you train locally on an NVIDIA GPU, install the CUDA-enabled PyTorch wheel matching your driver from [pytorch.org](https://pytorch.org/get-started/locally/).

### Dataset Setup (SDNET2018)

Download **SDNET2018** (Dorafshan et al., 2018) and extract it into `data/SDNET2018/` so the directory layout matches:

```text
data/SDNET2018/
├── D/  (CD/, UD/)
├── P/  (CP/, UP/)
└── W/  (CW/, UW/)
```

## Running the Notebooks

The primary workflow runs through the four notebooks in `notebooks/` (either locally via Jupyter or in Google Colab on a Tesla T4 runtime):

1. **`notebooks/01_dataset_exploration.ipynb`** — Scans `data/SDNET2018/`, checks class/surface counts, and writes the frozen 72/18/10 and 50/50 6-cell splits to `outputs/splits/`.
2. **`notebooks/02_train_ordering_experiments.ipynb`** — Trains MobileNetV3-Large across the 5 official seeds (`[42, 0, 314, 3407, 180698]`). Set `REGIME` in cell 3 to any key in `REGIMES` (`"random_full"`, `"surface_wpd"`, `"surface_dpw"`, `"class_u_to_c"`, `"class_c_to_u"`, `"balanced_random"`, `"balanced_c_to_u"`, `"balanced_u_to_c"`, `"balanced_c_to_u_no_decay"`) and run all cells.
3. **`notebooks/03_evaluation_and_figures.ipynb`** — Loads `outputs/metrics/`, inspects the cross-regime and per-surface summaries, and regenerates all paper figures.
4. **`notebooks/04_lrp_explainability.ipynb`** — Runs canonized `zennit 1.0.0` LRP (`EpsilonGammaBox`, detached `SqueezeExcitation` gates, signed-logit starting relevance) and inspects the comparative LRP summaries.

In Google Colab, clone or sync this repository to `/content/concrete-crack-detection` (or mount Google Drive), select a GPU runtime, and open any notebook in `notebooks/`.

### Optional CLI Runner

If you prefer running training or figure generation outside of notebooks:

```bash
# Train a regime from the command line (auto-generates splits on first run)
python scripts/train.py --regime surface_wpd
python scripts/train.py --regime class_u_to_c --seeds 42

# Regenerate the paper figures from outputs/metrics/
python scripts/generate_figures.py outputs/figures_generated
```

## Credits & Attribution

The baseline architecture, augmentation pipeline, and optimizer configuration follow the public SDNET2018 reproducibility benchmark by Eryılmaz et al. ([`bahadirery/repincv`](https://github.com/bahadirery/repincv), `task2`), extended here with stratified frozen splits, paired initial weights, SHA-256 sample-indexed augmentations, explicit ordering samplers, and canonized LRP attribution analysis via [`zennit`](https://github.com/chr5tphr/zennit).

## Citation

```bibtex
@inproceedings{gaertner2026ordering,
  author    = {G{\"a}rtner, Steffen},
  title     = {The Impact of Within-Epoch Batch Ordering on Classification and Attribution in Concrete Crack Detection},
  year      = {2026},
  note      = {Hochschule RheinMain}
}
```
