import csv
import json
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.cm import ScalarMappable
import pypdf

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "figures_generated")
)
os.makedirs(OUT_DIR, exist_ok=True)

with open(
    os.path.join(REPO_ROOT, "outputs", "metrics", "all_experiments", "all_experiments_summary.csv"),
    encoding="utf-8",
) as f:
    ALL_ROWS = {r["experiment_id"]: r for r in csv.DictReader(f)}

with open(
    os.path.join(REPO_ROOT, "outputs", "metrics", "surface_eval", "surface_eval_summary.json"),
    encoding="utf-8",
) as f:
    SURF_JSON = json.load(f)

with open(
    os.path.join(REPO_ROOT, "outputs", "metrics", "surface_eval", "surface_eval_per_seed.csv"),
    encoding="utf-8",
) as f:
    SURF_PER_SEED = list(csv.DictReader(f))

with open(
    os.path.join(REPO_ROOT, "outputs", "metrics", "comparative_lrp", "comparative_lrp_summary.json"),
    encoding="utf-8",
) as f:
    LRP_JSON = json.load(f)

with open(
    os.path.join(REPO_ROOT, "outputs", "metrics", "surface_eval", "surface_eval_dpw_summary.json"),
    encoding="utf-8",
) as f:
    DPW_SURF_JSON = json.load(f)


def load_5seed_summary(exp_folder):
    seeds = [42, 0, 314, 3407, 180698]
    wf1, cf1, auc = [], [], []
    for s in seeds:
        p = os.path.join(REPO_ROOT, "outputs", "metrics", exp_folder, f"{exp_folder}_adam_seed{s}_summary.json")
        with open(p, encoding="utf-8") as fh:
            tm = json.load(fh)["test_metrics"]
        cr_key = [k for k in tm["per_class"].keys() if "rack" in k or k == "0"][0]
        wf1.append(tm["weighted_f1_pct"])
        cf1.append(tm["per_class"][cr_key]["f1_pct"])
        auc.append(tm["roc_auc"])
    return {
        "weighted_f1_pct_mean": float(np.mean(wf1)),
        "weighted_f1_pct_std": float(np.std(wf1, ddof=1)),
        "cracked_f1_pct_mean": float(np.mean(cf1)),
        "cracked_f1_pct_std": float(np.std(cf1, ddof=1)),
        "roc_auc_mean": float(np.mean(auc)),
        "roc_auc_std": float(np.std(auc, ddof=1)),
    }


ALL_ROWS["14_order_deck_pavement_wall"] = load_5seed_summary("order_deck_pavement_wall")
ALL_ROWS["15_balanced_cracked_first_no_decay"] = load_5seed_summary("balanced_order_cracked_first_no_decay")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 8.5,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "mathtext.default": "regular",
})

# Canonical 9-run color palette (Okabe-Ito-inspired, distinct & high-contrast on white)
RUN_COLORS = {
    "03_baseline_random": "#0072B2",                  # 1. blue
    "11_balanced_random": "#2E9FDF",                  # 2. sky blue
    "14_order_deck_pavement_wall": "#117733",         # 3. dark green
    "06_order_wall_pavement_deck": "#009E73",         # 4. teal
    "05_order_uncracked_first": "#D55E00",            # 5. vermilion
    "08_order_cracked_first": "#D48806",              # 6. amber
    "10_balanced_uncracked_first": "#882255",         # 7. burgundy
    "09_balanced_cracked_first": "#C25B93",           # 8. rose
    "15_balanced_cracked_first_no_decay": "#6A3D9A",  # 9. purple
}

# Exact canonical order of all 9 runs
CANONICAL_RUNS = [
    ("03_baseline_random", r"Random (Full)"),
    ("11_balanced_random", r"Balanced Random"),
    ("14_order_deck_pavement_wall", r"Surface D $\rightarrow$ P $\rightarrow$ W"),
    ("06_order_wall_pavement_deck", r"Surface W $\rightarrow$ P $\rightarrow$ D"),
    ("05_order_uncracked_first", r"Class U $\rightarrow$ C"),
    ("08_order_cracked_first", r"Class C $\rightarrow$ U"),
    ("10_balanced_uncracked_first", r"Balanced U $\rightarrow$ C"),
    ("09_balanced_cracked_first", r"Balanced C $\rightarrow$ U"),
    ("15_balanced_cracked_first_no_decay", r"Balanced C $\rightarrow$ U (Const. LR)"),
]

# Semantic block colors for Figure 2 (within-epoch composition)
BLK_W = "#475569"      # slate (Walls)
BLK_P = "#0F766E"      # deep teal (Pavements)
BLK_D = "#92400E"      # warm brown (Bridge Decks)
BLK_UNCR = "#64748B"   # cool gray (Uncracked block)
BLK_CR = "#B91C1C"     # crimson (Cracked block)


def save_fig(fig, stem):
    fig.savefig(os.path.join(OUT_DIR, f"{stem}.pdf"), format="pdf", bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, f"{stem}.png"), format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def build_sdnet_sample_strip():
    """Figure 1: Single-column 2x3 sample strip of SDNET2018 patches."""
    sample_dir = os.path.join(REPO_ROOT, "outputs", "figures", "samples")
    grid = [
        [
            ("walls_cracked_outlined.pdf", "Walls (C)"),
            ("pavements_cracked_outlined.pdf", "Pavements (C)"),
            ("bridge_decks_cracked_outlined.pdf", "Decks (C)"),
        ],
        [
            ("walls_uncracked.pdf", "Walls (U)"),
            ("pavements_uncracked.pdf", "Pavements (U)"),
            ("bridge_decks_uncracked.pdf", "Decks (U)"),
        ],
    ]
    fig, axes = plt.subplots(2, 3, figsize=(3.55, 2.35))
    for r_idx, row in enumerate(grid):
        for c_idx, (fname, title) in enumerate(row):
            reader = pypdf.PdfReader(os.path.join(sample_dir, fname))
            img = reader.pages[0].images[0].image
            ax = axes[r_idx, c_idx]
            ax.imshow(img)
            ax.set_title(title, fontsize=7.6, fontweight="bold", pad=2.5)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#CBD5E1")
                sp.set_linewidth(0.6)
    plt.tight_layout(h_pad=0.35, w_pad=0.30)
    save_fig(fig, "sdnet2018_samples_strip")


def build_order_overview():
    """Figure 2: Within-epoch batch ordering overview in exact canonical order."""
    fig, ax = plt.subplots(figsize=(7.6, 3.65))
    ax.grid(False)

    curricula = [
        (
            "03_baseline_random",
            r"Random (Full)",
            "Full (158 b)",
            [(0, 1.0, RUN_COLORS["03_baseline_random"], "Mixed Cracked/Uncracked & W/P/D")],
        ),
        (
            "11_balanced_random",
            r"Balanced Random",
            "50/50 (35 b)",
            [(0, 1.0, RUN_COLORS["11_balanced_random"], "50/50 Mixed Cracked/Uncracked & W/P/D")],
        ),
        (
            "14_order_deck_pavement_wall",
            r"Surface D $\rightarrow$ P $\rightarrow$ W",
            "Full (158 b)",
            [
                (0, 9806 / 40385, BLK_D, "D"),
                (9806 / 40385, 17520 / 40385, BLK_P, "P"),
                ((9806 + 17520) / 40385, 13059 / 40385, BLK_W, "W"),
            ],
        ),
        (
            "06_order_wall_pavement_deck",
            r"Surface W $\rightarrow$ P $\rightarrow$ D",
            "Full (158 b)",
            [
                (0, 13059 / 40385, BLK_W, "W"),
                (13059 / 40385, 17520 / 40385, BLK_P, "P"),
                ((13059 + 17520) / 40385, 9806 / 40385, BLK_D, "D"),
            ],
        ),
        (
            "05_order_uncracked_first",
            r"Class U $\rightarrow$ C",
            "Full (158 b)",
            [(0, 34277 / 40385, BLK_UNCR, "Uncracked (34,277)"), (34277 / 40385, 6108 / 40385, BLK_CR, "C")],
        ),
        (
            "08_order_cracked_first",
            r"Class C $\rightarrow$ U",
            "Full (158 b)",
            [(0, 6108 / 40385, BLK_CR, "C"), (6108 / 40385, 34277 / 40385, BLK_UNCR, "Uncracked (34,277)")],
        ),
        (
            "10_balanced_uncracked_first",
            r"Balanced U $\rightarrow$ C",
            "50/50 (35 b)",
            [(0, 0.5, BLK_UNCR, "Uncracked (4,434)"), (0.5, 0.5, BLK_CR, "Cracked (4,434)")],
        ),
        (
            "09_balanced_cracked_first",
            r"Balanced C $\rightarrow$ U",
            "50/50 (35 b)",
            [(0, 0.5, BLK_CR, "Cracked (4,434)"), (0.5, 0.5, BLK_UNCR, "Uncracked (4,434)")],
        ),
        (
            "15_balanced_cracked_first_no_decay",
            r"Balanced C $\rightarrow$ U (Const. LR)",
            "50/50 (35 b)",
            [(0, 0.5, BLK_CR, "Cracked (const. LR)"), (0.5, 0.5, BLK_UNCR, "Uncracked (const. LR)")],
        ),
    ]

    y_pos = np.arange(len(curricula))[::-1]
    for y, (eid, _lbl, regime_tag, segs) in zip(y_pos, curricula):
        # Small canonical run-color indicator bar at the left edge
        ax.barh(y, 0.026, left=-0.036, height=0.64, color=RUN_COLORS[eid], edgecolor="none", clip_on=False)
        for start, width, color, text in segs:
            ax.barh(y, width, left=start, height=0.64, color=color, edgecolor="white", linewidth=1.0)
            ax.text(start + width / 2, y, text, va="center", ha="center", color="white", fontsize=7.4, fontweight="bold")
        ax.text(1.015, y, regime_tag, va="center", ha="left", fontsize=7.3, color="#334155")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([c[1] for c in curricula], fontsize=8.0)
    ax.tick_params(axis="y", pad=12)
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Normalized Within-Epoch Training Progress (Batch Order)", fontsize=8.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    handles = [
        mpatches.Patch(color=RUN_COLORS["03_baseline_random"], label="Random (Full)"),
        mpatches.Patch(color=RUN_COLORS["11_balanced_random"], label="Balanced Random"),
        mpatches.Patch(color=BLK_W, label="Walls (W)"),
        mpatches.Patch(color=BLK_P, label="Pavements (P)"),
        mpatches.Patch(color=BLK_D, label="Bridge Decks (D)"),
        mpatches.Patch(color=BLK_UNCR, label="Uncracked Block (U)"),
        mpatches.Patch(color=BLK_CR, label="Cracked Block (C)"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, 1.16), ncol=4, frameon=False, fontsize=7.3)
    plt.tight_layout()
    save_fig(fig, "within_epoch_order_overview")


def build_metric_comparison():
    """Figure 3: 5-seed test metrics across all 9 runs in canonical order & colors."""
    x = np.arange(len(CANONICAL_RUNS))
    colors = [RUN_COLORS[eid] for eid, _ in CANONICAL_RUNS]
    labels = [lbl for _, lbl in CANONICAL_RUNS]

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.55))
    for ax, (col, title, ylim, is_auc) in zip(
        axes,
        [
            ("weighted_f1_pct", "Weighted F1 (%)", (0, 108), False),
            ("cracked_f1_pct", "Cracked F1 (%)", (0, 95), False),
            ("roc_auc", "ROC-AUC", (0.35, 1.06), True),
        ],
    ):
        means = [float(ALL_ROWS[eid][col + "_mean"]) for eid, _ in CANONICAL_RUNS]
        stds = [float(ALL_ROWS[eid][col + "_std"]) for eid, _ in CANONICAL_RUNS]
        ax.bar(x, means, yerr=stds, capsize=2.5, color=colors, edgecolor="#1E293B", linewidth=0.5, width=0.66)
        if is_auc:
            ax.axhline(0.5, color="#64748B", linestyle=":", linewidth=1.0)
        for xi, m, s in zip(x, means, stds):
            txt = f"{m:.2f}" if is_auc else f"{m:.1f}"
            ax.text(
                xi,
                min(ylim[1] - 0.04 * (ylim[1] - ylim[0]), m + s + 0.025 * (ylim[1] - ylim[0])),
                txt,
                ha="center",
                va="bottom",
                fontsize=6.4,
                fontweight="bold",
            )
        ax.set_title(title, fontsize=9.0, fontweight="bold", pad=6)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=6.9, rotation=38, ha="right")
        ax.set_ylim(*ylim)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout()
    save_fig(fig, "metric_comparison")


def build_training_trajectories():
    """Figure 4: Validation log-loss & LR schedule in exact canonical order & colors."""
    regimes = [
        ("03_baseline_random", "multiseed", "baseline_adam_seed", r"Random (Full)", "-"),
        ("11_balanced_random", "balanced_baseline_random", "balanced_baseline_random_adam_seed", r"Balanced Random", (0, (4, 1.5))),
        ("14_order_deck_pavement_wall", "order_deck_pavement_wall", "order_deck_pavement_wall_adam_seed", r"Surface D $\rightarrow$ P $\rightarrow$ W", "-."),
        ("06_order_wall_pavement_deck", "order_wall_pavement_deck", "order_wall_pavement_deck_adam_seed", r"Surface W $\rightarrow$ P $\rightarrow$ D", "--"),
        ("05_order_uncracked_first", "order_uncracked_first", "order_uncracked_first_adam_seed", r"Class U $\rightarrow$ C", ":"),
        ("09_balanced_cracked_first", "balanced_order_cracked_first", "balanced_order_cracked_first_adam_seed", r"Balanced C $\rightarrow$ U", (0, (3, 1, 1, 1))),
        ("15_balanced_cracked_first_no_decay", "balanced_order_cracked_first_no_decay", "balanced_order_cracked_first_no_decay_adam_seed", r"Balanced C $\rightarrow$ U (Const. LR)", (0, (5, 1))),
    ]
    seeds = [42, 0, 314, 3407, 180698]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.15))
    for eid, folder, prefix, label, ls in regimes:
        color = RUN_COLORS[eid]
        losses, lrs = [], []
        for s in seeds:
            path = os.path.join(REPO_ROOT, "outputs", "metrics", folder, f"{prefix}{s}_history.csv")
            with open(path, encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            losses.append([float(r["val_log_loss"]) for r in rows])
            lrs.append([float(r["lr"]) for r in rows])
        loss_arr = np.array(losses)
        lr_arr = np.array(lrs)
        ep = np.arange(1, loss_arr.shape[1] + 1)
        m_loss, s_loss = loss_arr.mean(axis=0), loss_arr.std(axis=0, ddof=1)
        axes[0].plot(ep, m_loss, label=label, color=color, linestyle=ls, linewidth=1.65)
        axes[0].fill_between(ep, m_loss - s_loss, m_loss + s_loss, color=color, alpha=0.12)
        axes[1].plot(ep, lr_arr.mean(axis=0), label=label, color=color, linestyle=ls, linewidth=1.65)

    axes[0].set_xlabel("Epoch", fontsize=8.4)
    axes[0].set_ylabel("Validation Log-Loss", fontsize=8.4)
    axes[0].set_title(r"Validation Log-Loss (5-Seed Mean $\pm$ Std)", fontsize=8.8, fontweight="bold")
    axes[0].set_xlim(1, 50)
    axes[0].set_ylim(0.12, 0.72)
    axes[0].grid(True, linestyle="--", alpha=0.25)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    axes[1].set_xlabel("Epoch", fontsize=8.4)
    axes[1].set_ylabel("Learning Rate (log scale)", fontsize=8.4)
    axes[1].set_title("Learning-Rate Schedule Decay", fontsize=8.8, fontweight="bold")
    axes[1].set_yscale("log")
    axes[1].set_xlim(1, 50)
    axes[1].grid(True, linestyle="--", alpha=0.25)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.0)

    plt.tight_layout()
    save_fig(fig, "training_trajectories")


def _compute_surface_f1_matrices():
    """Compute exact 5-seed mean F1 (%) and delta vs Random (Full) for D->P->W and W->P->D."""
    base_per_seed = {}
    for r in SURF_PER_SEED:
        if r["experiment"] == "baseline_random":
            base_per_seed[(int(r["seed"]), r["scope"])] = (
                float(r["cracked_f1_pct"]),
                float(r["uncracked_f1_pct"]),
            )

    scopes = ["W", "P", "D", "Overall"]

    # W -> P -> D from surface_eval_summary.json
    wpd_vals = np.zeros((4, 2))
    wpd_deltas = np.zeros((4, 2))
    for i, sc in enumerate(scopes):
        m = SURF_JSON["aggregated_mean_std"]["order_wall_pavement_deck"][sc]["metrics"]
        d = SURF_JSON["aggregated_mean_std"]["delta_06_minus_baseline"][sc]["metrics"]
        wpd_vals[i, 0] = m["cracked_f1_pct"]["mean"]
        wpd_vals[i, 1] = m["uncracked_f1_pct"]["mean"]
        wpd_deltas[i, 0] = d["cracked_f1_pct"]["mean"]
        wpd_deltas[i, 1] = d["uncracked_f1_pct"]["mean"]

    # D -> P -> W from surface_eval_dpw_summary.json confusion matrices
    dpw_vals = np.zeros((4, 2))
    dpw_deltas = np.zeros((4, 2))
    for i, sc in enumerate(scopes):
        cf1s, uf1s, dcf1s, duf1s = [], [], [], []
        for row in DPW_SURF_JSON["per_seed"]:
            if row["scope"] != sc:
                continue
            cm = row["confusion_matrix"]
            tp_c, fn_c = cm[0][0], cm[0][1]
            fp_c, tn_u = cm[1][0], cm[1][1]
            c_f1 = 2.0 * tp_c / (2.0 * tp_c + fp_c + fn_c) * 100.0
            u_f1 = 2.0 * tn_u / (2.0 * tn_u + fn_c + fp_c) * 100.0
            cf1s.append(c_f1)
            uf1s.append(u_f1)
            b_cf1, b_uf1 = base_per_seed[(int(row["seed"]), sc)]
            dcf1s.append(c_f1 - b_cf1)
            duf1s.append(u_f1 - b_uf1)
        dpw_vals[i, 0] = float(np.mean(cf1s))
        dpw_vals[i, 1] = float(np.mean(uf1s))
        dpw_deltas[i, 0] = float(np.mean(dcf1s))
        dpw_deltas[i, 1] = float(np.mean(duf1s))

    return dpw_vals, dpw_deltas, wpd_vals, wpd_deltas


def build_surface_f1_matrices():
    """Figure 5: Two side-by-side single-column Surface x Class F1 matrices (D->P->W and W->P->D)."""
    dpw_vals, dpw_deltas, wpd_vals, wpd_deltas = _compute_surface_f1_matrices()

    fig, axes = plt.subplots(1, 2, figsize=(3.55, 2.45))
    fig.subplots_adjust(wspace=0.25, left=0.11, right=0.98, top=0.78, bottom=0.05)

    norm = TwoSlopeNorm(vmin=-13.0, vcenter=0.0, vmax=2.0)
    cmap = plt.get_cmap("RdBu")

    panels = [
        (axes[0], r"D $\rightarrow$ P $\rightarrow$ W", RUN_COLORS["14_order_deck_pavement_wall"], dpw_vals, dpw_deltas),
        (axes[1], r"W $\rightarrow$ P $\rightarrow$ D", RUN_COLORS["06_order_wall_pavement_deck"], wpd_vals, wpd_deltas),
    ]
    row_labels = ["W", "P", "D", "ALL"]
    col_labels = ["C", "U"]

    for idx, (ax, title, accent, vals, deltas) in enumerate(panels):
        ax.set_xlim(0, 2)
        ax.set_ylim(0, 4.12)
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)

        # Draw cells with gap before ALL row for double horizontal rule
        row_tops = [0.0, 1.0, 2.0, 3.12]
        for r in range(4):
            y0 = row_tops[r]
            for c in range(2):
                d_val = deltas[r, c]
                # Soft tint: blend cmap color with white so text stays crisp
                rgba = cmap(norm(d_val))
                bg = tuple(0.62 * 1.0 + 0.38 * ch for ch in rgba[:3])
                rect = mpatches.Rectangle((c, y0), 1.0, 1.0, facecolor=bg, edgecolor="#94A3B8", linewidth=0.55)
                ax.add_patch(rect)
                ax.text(
                    c + 0.5,
                    y0 + 0.39,
                    f"{vals[r, c]:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=7.7,
                    fontweight="bold",
                    color="#0F172A",
                )
                d_str = f"({d_val:+.1f})" if abs(d_val) >= 0.05 else "(0.0)"
                d_col = "#991B1B" if d_val <= -2.0 else ("#475569" if abs(d_val) < 2.0 else "#166534")
                ax.text(
                    c + 0.5,
                    y0 + 0.74,
                    d_str,
                    ha="center",
                    va="center",
                    fontsize=6.3,
                    color=d_col,
                    fontweight="bold" if d_val <= -2.0 else "normal",
                )

        # Double horizontal rule separating W/P/D from ALL
        ax.plot([0, 2], [3.03, 3.03], color="#1E293B", linewidth=0.9)
        ax.plot([0, 2], [3.09, 3.09], color="#1E293B", linewidth=0.9)
        # Outer frame around W/P/D and ALL
        ax.plot([0, 2], [0.0, 0.0], color="#1E293B", linewidth=1.0)
        ax.plot([0, 2], [4.12, 4.12], color="#1E293B", linewidth=1.0)

        # Column headers
        for c, clbl in enumerate(col_labels):
            ax.text(c + 0.5, -0.16, clbl, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1E293B")

        # Row labels on left of each matrix
        if idx == 0:
            for r, rlbl in enumerate(row_labels):
                ax.text(
                    -0.12,
                    row_tops[r] + 0.5,
                    rlbl,
                    ha="right",
                    va="center",
                    fontsize=7.6,
                    fontweight="bold",
                    color="#1E293B",
                )
        else:
            for r, rlbl in enumerate(row_labels):
                ax.text(
                    -0.10,
                    row_tops[r] + 0.5,
                    rlbl,
                    ha="right",
                    va="center",
                    fontsize=6.8,
                    color="#64748B",
                )

        # Matrix title with run-color underline (generous gap above C / U)
        ax.text(1.0, -0.82, title, ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=accent)
        ax.plot([0.12, 1.88], [-0.68, -0.68], color=accent, linewidth=1.7, clip_on=False)

    save_fig(fig, "surface_f1_matrices")


def recolor_shift_panel(orig_img, shift_img):
    orig = np.asarray(orig_img.convert("RGB"), dtype=np.float32) / 255.0
    sh = np.asarray(shift_img.convert("RGB"), dtype=np.float32) / 255.0
    h = min(orig.shape[0], sh.shape[0])
    w = min(orig.shape[1], sh.shape[1])
    orig = orig[:h, :w]
    sh = sh[:h, :w]
    gray = 0.299 * orig[:, :, 0] + 0.587 * orig[:, :, 1] + 0.114 * orig[:, :, 2]
    diff_rb = sh[:, :, 0] - sh[:, :, 2]
    base_rb = orig[:, :, 0] - orig[:, :, 2]
    signed = diff_rb - 0.35 * base_rb
    scale = max(float(np.percentile(np.abs(signed), 99.5)), 1e-4)
    norm = np.clip(signed / scale, -1.0, 1.0)
    cmap = plt.get_cmap("PRGn")
    rgba = cmap(0.5 + 0.5 * norm)
    alpha = np.clip(np.abs(norm) ** 0.75 * 0.88, 0.0, 0.88)[:, :, None]
    base_rgb = np.stack([gray, gray, gray], axis=-1) * 0.88 + 0.08
    blended = (1.0 - alpha) * base_rgb + alpha * rgba[:, :, :3]
    return np.clip(blended, 0.0, 1.0)


def build_wall_forgetting_average():
    """Figure 6: 5-seed mean LRP attributions on forgotten wall cracks in canonical column order."""
    src_pdf = os.path.join(
        REPO_ROOT, "outputs", "figures", "comparative_lrp", "comparative_lrp_wall_forgetting_cases.pdf"
    )
    reader = pypdf.PdfReader(src_pdf)
    panels = [im.image for im in reader.pages[0].images[:20]]
    cases = LRP_JSON["wall_forgetting_findings"]["per_case_breakdown"]

    selected_rows = [0, 1]
    fig = plt.figure(figsize=(10.2, 4.9))
    gs = fig.add_gridspec(3, 5, height_ratios=[1.0, 1.0, 0.08], hspace=0.22, wspace=0.08)

    col_titles = [
        "Original Wall Patch\n(Crack Region Outlined)",
        "Random (Full)\n5-Seed Mean LRP",
        "Balanced Random\n5-Seed Mean LRP",
        r"Surface W $\rightarrow$ P $\rightarrow$ D" + "\n5-Seed Mean LRP",
        "Attribution Shift\n(Surface minus Random)",
    ]
    col_title_colors = [
        "#0F172A",
        RUN_COLORS["03_baseline_random"],
        RUN_COLORS["11_balanced_random"],
        RUN_COLORS["06_order_wall_pavement_deck"],
        "#0F172A",
    ]

    crack_boxes = [
        [(230, 32), (282, 32), (275, 232), (225, 232)],
        [(18, 30), (195, 78), (242, 165), (228, 342), (178, 342), (186, 175), (145, 108), (18, 68)],
    ]

    for r_idx, case_idx in enumerate(selected_rows):
        row_imgs = panels[case_idx * 5 : (case_idx + 1) * 5]
        c_info = cases[case_idx]
        exps = c_info["experiments"]
        p_rand = exps["03_baseline_random"]["prob_cracked_mean"]
        p_bal = exps["11_balanced_random"]["prob_cracked_mean"]
        p_surf = exps["06_order_wall_pavement_deck"]["prob_cracked_mean"]
        dp = p_surf - p_rand

        # Canonical order: Random (Full), Balanced Random, Surface W->P->D, Shift
        display_imgs = [
            row_imgs[0],
            row_imgs[1],
            row_imgs[4],
            row_imgs[2],
            recolor_shift_panel(row_imgs[0], row_imgs[3]),
        ]
        sub_labels = [
            f"Wall Crack Sample {'AB'[r_idx]}",
            f"Mean P(C) = {p_rand:.2f} (5/5 TP)",
            f"Mean P(C) = {p_bal:.2f} (3/5 TP)",
            f"Mean P(C) = {p_surf:.2f} (5/5 FN)",
            rf"$\Delta$ P(C) = {dp:+.2f}",
        ]

        for col in range(5):
            ax = fig.add_subplot(gs[r_idx, col])
            ax.imshow(display_imgs[col])
            if col == 0:
                poly = mpatches.Polygon(
                    crack_boxes[r_idx],
                    closed=True,
                    fill=False,
                    edgecolor="#D97706",
                    linestyle="--",
                    linewidth=1.5,
                )
                ax.add_patch(poly)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#CBD5E1")
                sp.set_linewidth(0.6)
            if r_idx == 0:
                ax.set_title(col_titles[col], fontsize=8.4, fontweight="bold", pad=6, color=col_title_colors[col])
            ax.set_xlabel(sub_labels[col], fontsize=7.6, labelpad=3)
            if col == 0:
                ax.set_ylabel(f"Wall Case {r_idx + 1}", fontsize=8.2, fontweight="bold", labelpad=5)

    cax_lrp = fig.add_subplot(gs[2, 1:4])
    pos1 = cax_lrp.get_position()
    cax_lrp.set_position([pos1.x0, pos1.y0, pos1.width - 0.035, pos1.height])
    sm_lrp = ScalarMappable(norm=Normalize(vmin=-1.0, vmax=1.0), cmap="coolwarm")
    cb1 = fig.colorbar(sm_lrp, cax=cax_lrp, orientation="horizontal", ticks=[-1.0, -0.5, 0.0, 0.5, 1.0])
    cb1.set_label("5-Seed Mean LRP Relevance (Blue = Against Crack, Red = For Crack)", fontsize=7.6)
    cb1.ax.tick_params(labelsize=7.0)

    cax_shift = fig.add_subplot(gs[2, 4:5])
    pos2 = cax_shift.get_position()
    cax_shift.set_position([pos2.x0 + 0.012, pos2.y0, pos2.width - 0.012, pos2.height])
    sm_shift = ScalarMappable(norm=Normalize(vmin=-0.45, vmax=0.45), cmap="PRGn")
    cb2 = fig.colorbar(sm_shift, cax=cax_shift, orientation="horizontal", ticks=[-0.4, 0.0, 0.4])
    cb2.set_label("Purple = Lost, Green = Gained", fontsize=6.9)
    cb2.ax.tick_params(labelsize=6.8)

    fig.suptitle(
        "5-Seed Average Model Attributions on Representative Forgotten Wall Cracks",
        fontsize=9.8,
        fontweight="bold",
        y=0.98,
    )
    save_fig(fig, "lrp_wall_forgetting_cases")


if __name__ == "__main__":
    build_sdnet_sample_strip()
    build_order_overview()
    build_metric_comparison()
    build_training_trajectories()
    build_surface_f1_matrices()
    build_wall_forgetting_average()
    print("GENERATED ALL 6 FIGURES IN:", OUT_DIR)
