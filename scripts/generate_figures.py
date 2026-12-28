import csv
import json
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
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
    os.path.join(REPO_ROOT, "outputs", "metrics", "surface_eval", "surface_eval_summary.csv"),
    encoding="utf-8",
) as f:
    SURF_ROWS = {(r["group"], r["scope"]): r for r in csv.DictReader(f)}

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
})

C_RAND = "#0072B2"
C_SURF = "#009E73"
C_BALR = "#56B4E9"
C_CLS1 = "#D55E00"
C_CLS2 = "#E69F00"
C_BAL1 = "#CC79A7"
C_BAL2 = "#882255"
C_UNCR = "#64748B"


def save_fig(fig, stem):
    fig.savefig(os.path.join(OUT_DIR, f"{stem}.pdf"), format="pdf", bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, f"{stem}.png"), format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def build_order_overview():
    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    ax.grid(False)
    curricula = [
        ("Random (Full, 158 b)", [(0, 1.0, C_RAND, "Mixed Cracked/Uncracked & W/P/D")]),
        (
            "Surface W->P->D (Full)",
            [
                (0, 13059 / 40385, C_RAND, "W"),
                (13059 / 40385, 17520 / 40385, C_SURF, "P"),
                ((13059 + 17520) / 40385, 9806 / 40385, C_BAL1, "D"),
            ],
        ),
        (
            "Surface D->P->W (Full)",
            [
                (0, 9806 / 40385, C_BAL1, "D"),
                (9806 / 40385, 17520 / 40385, C_SURF, "P"),
                ((9806 + 17520) / 40385, 13059 / 40385, C_RAND, "W"),
            ],
        ),
        (
            "Class U->C (Full)",
            [(0, 34277 / 40385, C_UNCR, "Uncracked (34,277)"), (34277 / 40385, 6108 / 40385, C_CLS1, "C")],
        ),
        (
            "Class C->U (Full)",
            [(0, 6108 / 40385, C_CLS1, "C"), (6108 / 40385, 34277 / 40385, C_UNCR, "Uncracked (34,277)")],
        ),
        ("Balanced Random (35 b)", [(0, 1.0, C_BALR, "50/50 Mixed Cracked/Uncracked & W/P/D")]),
        ("Balanced C->U (50/50)", [(0, 0.5, C_CLS1, "Cracked (4,434)"), (0.5, 0.5, C_UNCR, "Uncracked (4,434)")]),
        ("Bal. C->U No Decay", [(0, 0.5, C_CLS1, "Cracked (const. lr)"), (0.5, 0.5, C_UNCR, "Uncracked (const. lr)")]),
        ("Balanced U->C (50/50)", [(0, 0.5, C_UNCR, "Uncracked (4,434)"), (0.5, 0.5, C_CLS1, "Cracked (4,434)")]),
    ]
    y_pos = np.arange(len(curricula))[::-1]
    for y, (_, segs) in zip(y_pos, curricula):
        for start, width, color, text in segs:
            ax.barh(y, width, left=start, height=0.64, color=color, edgecolor="white", linewidth=1.0)
            ax.text(start + width / 2, y, text, va="center", ha="center", color="white", fontsize=7.5, fontweight="bold")
    ax.axhline(3.5, color="#94A3B8", linestyle="--", linewidth=0.9)
    ax.text(1.015, 6.0, "Full Imbalanced\n(N = 40,385)", va="center", ha="left", fontsize=7.8, color="#334155", fontweight="bold")
    ax.text(1.015, 1.5, "50/50 6-Cell\n(N = 8,868)", va="center", ha="left", fontsize=7.8, color="#334155", fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([c[0] for c in curricula], fontsize=8.0)
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Normalized Within-Epoch Training Progress (Batch Order)", fontsize=8.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    handles = [
        mpatches.Patch(color=C_RAND, label="Random (Full) / Walls"),
        mpatches.Patch(color=C_SURF, label="Pavements (P)"),
        mpatches.Patch(color=C_BAL1, label="Bridge Decks (D)"),
        mpatches.Patch(color=C_UNCR, label="Uncracked Block"),
        mpatches.Patch(color=C_CLS1, label="Cracked Block"),
        mpatches.Patch(color=C_BALR, label="Balanced Random"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3, frameon=False, fontsize=7.4)
    plt.tight_layout()
    save_fig(fig, "within_epoch_order_overview")


def build_metric_comparison():
    order_ids = [
        ("03_baseline_random", "Random (Full)", C_RAND),
        ("14_order_deck_pavement_wall", "Surface D->P->W", "#117733"),
        ("06_order_wall_pavement_deck", "Surface W->P->D", C_SURF),
        ("11_balanced_random", "Bal. Random", C_BALR),
        ("05_order_uncracked_first", "Class U->C", C_CLS1),
        ("08_order_cracked_first", "Class C->U", C_CLS2),
        ("09_balanced_cracked_first", "Bal. C->U", C_BAL1),
        ("15_balanced_cracked_first_no_decay", "Bal. C->U (const. lr)", "#AA4499"),
        ("10_balanced_uncracked_first", "Bal. U->C", C_BAL2),
    ]
    x = np.arange(len(order_ids))
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.4))
    for ax, (col, title, ylim, is_auc) in zip(
        axes,
        [
            ("weighted_f1_pct", "Weighted F1 (%)", (0, 108), False),
            ("cracked_f1_pct", "Cracked F1 (%)", (0, 95), False),
            ("roc_auc", "ROC-AUC", (0.35, 1.06), True),
        ],
    ):
        means = [float(ALL_ROWS[eid][col + "_mean"]) for eid, _, _ in order_ids]
        stds = [float(ALL_ROWS[eid][col + "_std"]) for eid, _, _ in order_ids]
        ax.bar(x, means, yerr=stds, capsize=2.5, color=[c[2] for c in order_ids], edgecolor="#1E293B", linewidth=0.5, width=0.66)
        if is_auc:
            ax.axhline(0.5, color="#64748B", linestyle=":", linewidth=1.0)
        for xi, m, s in zip(x, means, stds):
            txt = f"{m:.2f}" if is_auc else f"{m:.1f}"
            ax.text(xi, min(ylim[1] - 0.04 * (ylim[1] - ylim[0]), m + s + 0.025 * (ylim[1] - ylim[0])), txt, ha="center", va="bottom", fontsize=6.4, fontweight="bold")
        ax.set_title(title, fontsize=9.0, fontweight="bold", pad=6)
        ax.set_xticks(x)
        ax.set_xticklabels([c[1] for c in order_ids], fontsize=7.0, rotation=36, ha="right")
        ax.set_ylim(*ylim)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout()
    save_fig(fig, "metric_comparison")


def build_balanced_ablation():
    bal_ids = [
        ("11_balanced_random", "Bal. Random\n(Control)", C_BALR),
        ("09_balanced_cracked_first", "Bal. Class\n(C -> U)", C_BAL1),
        ("10_balanced_uncracked_first", "Bal. Class\n(U -> C)", C_BAL2),
    ]
    bx = np.arange(len(bal_ids))
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.7))
    for ax, (col, title, ylim, is_auc) in zip(
        axes,
        [
            ("weighted_f1_pct", "Weighted F1 (%)", (0, 108), False),
            ("cracked_f1_pct", "Cracked F1 (%)", (0, 88), False),
            ("roc_auc", "ROC-AUC", (0.35, 1.04), True),
        ],
    ):
        means = [float(ALL_ROWS[eid][col + "_mean"]) for eid, _, _ in bal_ids]
        stds = [float(ALL_ROWS[eid][col + "_std"]) for eid, _, _ in bal_ids]
        ax.bar(bx, means, yerr=stds, capsize=4, color=[c[2] for c in bal_ids], edgecolor="#1E293B", linewidth=0.6, width=0.54)
        if is_auc:
            ax.axhline(0.5, color="#64748B", linestyle=":", linewidth=1.0)
        for xi, m, s in zip(bx, means, stds):
            txt = f"{m:.3f}" if is_auc else f"{m:.1f}%"
            ax.text(xi, min(ylim[1] - 0.05 * (ylim[1] - ylim[0]), m + s + 0.03 * (ylim[1] - ylim[0])), txt, ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.set_title(title, fontsize=9.0, fontweight="bold")
        ax.set_xticks(bx)
        ax.set_xticklabels([c[1] for c in bal_ids], fontsize=8.0)
        ax.set_ylim(*ylim)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout()
    save_fig(fig, "balanced_ablation")


def build_surface_delta():
    scopes = [
        ("W", "Walls (W)"),
        ("P", "Pavements (P)"),
        ("D", "Bridge Decks (D)"),
        ("Overall", "Overall"),
    ]
    sx = np.arange(len(scopes))
    w = 0.19
    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    series = [
        (
            "W->P->D: Delta Cr. Recall",
            [float(SURF_ROWS[("delta_06_minus_baseline", s)]["cracked_recall_pct_mean"]) for s, _ in scopes],
            [float(SURF_ROWS[("delta_06_minus_baseline", s)]["cracked_recall_pct_std"]) for s, _ in scopes],
            C_BAL2,
        ),
        (
            "D->P->W: Delta Cr. Recall",
            [float(DPW_SURF_JSON["aggregated"][s]["delta_cracked_recall_pct"]["mean"]) for s, _ in scopes],
            [float(DPW_SURF_JSON["aggregated"][s]["delta_cracked_recall_pct"]["std"]) for s, _ in scopes],
            C_BAL1,
        ),
        (
            "W->P->D: Delta Cr. F1",
            [float(SURF_ROWS[("delta_06_minus_baseline", s)]["cracked_f1_pct_mean"]) for s, _ in scopes],
            [float(SURF_ROWS[("delta_06_minus_baseline", s)]["cracked_f1_pct_std"]) for s, _ in scopes],
            C_CLS1,
        ),
        (
            "D->P->W: Delta Cr. F1",
            [float(DPW_SURF_JSON["aggregated"][s]["delta_cracked_f1_pct"]["mean"]) for s, _ in scopes],
            [float(DPW_SURF_JSON["aggregated"][s]["delta_cracked_f1_pct"]["std"]) for s, _ in scopes],
            C_CLS2,
        ),
    ]
    for i, (lbl, means, stds, colr) in enumerate(series):
        pos = sx + (i - 1.5) * w
        ax.bar(pos, means, yerr=stds, width=w, capsize=3.0, color=colr, edgecolor="#1E293B", linewidth=0.5, label=lbl)
        for px, m, s in zip(pos, means, stds):
            va = "top" if m < 0 else "bottom"
            offset = -(s + 0.7) if m < 0 else (s + 0.7)
            lbl_txt = f"{m:+.1f}" if abs(m) >= 0.1 else f"{m:+.2f}"
            ax.text(px, m + offset, lbl_txt, ha="center", va=va, fontsize=8.0, fontweight="bold")
    ax.axhline(0, color="#1E293B", linewidth=0.9)
    ax.set_xticks(sx)
    ax.set_xticklabels([s[1] for s in scopes], fontsize=9.2, fontweight="bold")
    ax.set_ylabel("Paired Delta vs. Random Full (pp)", fontsize=9.2)
    ax.tick_params(axis="y", labelsize=8.6)
    ax.set_ylim(-24.5, 9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0)
    plt.tight_layout()
    save_fig(fig, "surface_delta_comparison")


def build_lrp_similarity():
    lrp_exps = [
        ("06_order_wall_pavement_deck", "Surface W->P->D", C_SURF),
        ("11_balanced_random", "Bal. Random", C_BALR),
        ("05_order_uncracked_first", "Class U->C", C_CLS1),
        ("08_order_cracked_first", "Class C->U", C_CLS2),
        ("09_balanced_cracked_first", "Bal. C->U", C_BAL1),
        ("10_balanced_uncracked_first", "Bal. U->C", C_BAL2),
    ]
    lx = np.arange(len(lrp_exps))
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.2))
    for ax, (key, title, ylim) in zip(
        axes,
        [
            ("cosine_sim_vs_baseline", "Cosine Similarity vs. Random", (-0.15, 0.78)),
            ("spearman_corr_vs_baseline", "Spearman Corr. vs. Random", (-0.08, 0.48)),
            ("top10_pos_iou_vs_baseline", "Top-10% Positive IoU", (0.0, 0.45)),
        ],
    ):
        means = [LRP_JSON["per_experiment_summary"][eid]["scopes"]["Overall"][key + "_mean"] for eid, _, _ in lrp_exps]
        stds = [LRP_JSON["per_experiment_summary"][eid]["scopes"]["Overall"][key + "_std"] for eid, _, _ in lrp_exps]
        ax.bar(lx, means, yerr=stds, capsize=3, color=[e[2] for e in lrp_exps], edgecolor="#1E293B", linewidth=0.5, width=0.64)
        ax.axhline(0, color="#1E293B", linewidth=0.7)
        for xi, m, s in zip(lx, means, stds):
            y_txt = m + s + 0.02 * (ylim[1] - ylim[0]) if m >= 0 else m - s - 0.03 * (ylim[1] - ylim[0])
            va = "bottom" if m >= 0 else "top"
            ax.text(xi, y_txt, f"{m:.2f}", ha="center", va=va, fontsize=7.0, fontweight="bold")
        ax.set_title(title, fontsize=8.8, fontweight="bold")
        ax.set_xticks(lx)
        ax.set_xticklabels([e[1] for e in lrp_exps], fontsize=7.6, rotation=32, ha="right")
        ax.set_ylim(*ylim)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout()
    save_fig(fig, "lrp_similarity_comparison")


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
        "Surface (W->P->D)\n5-Seed Mean LRP",
        "Balanced Random\n5-Seed Mean LRP",
        "Attribution Shift\n(Surface minus Random)",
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
        p_surf = exps["06_order_wall_pavement_deck"]["prob_cracked_mean"]
        p_bal = exps["11_balanced_random"]["prob_cracked_mean"]
        dp = p_surf - p_rand

        display_imgs = [
            row_imgs[0],
            row_imgs[1],
            row_imgs[2],
            row_imgs[4],
            recolor_shift_panel(row_imgs[0], row_imgs[3]),
        ]
        sub_labels = [
            f"Wall Crack Sample {'AB'[r_idx]}",
            f"Mean P(C) = {p_rand:.2f} (5/5 TP)",
            f"Mean P(C) = {p_surf:.2f} (5/5 FN)",
            f"Mean P(C) = {p_bal:.2f} (3/5 TP)",
            f"Delta P(C) = {dp:+.2f}",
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
                ax.set_title(col_titles[col], fontsize=8.4, fontweight="bold", pad=6)
            ax.set_xlabel(sub_labels[col], fontsize=7.6, labelpad=3)
            if col == 0:
                ax.set_ylabel(f"Wall Case {r_idx + 1}", fontsize=8.2, fontweight="bold", labelpad=5)

    cax_lrp = fig.add_subplot(gs[2, 1:4])
    sm_lrp = ScalarMappable(norm=Normalize(vmin=-1.0, vmax=1.0), cmap="coolwarm")
    cb1 = fig.colorbar(sm_lrp, cax=cax_lrp, orientation="horizontal", ticks=[-1.0, -0.5, 0.0, 0.5, 1.0])
    cb1.set_label("5-Seed Mean LRP Relevance (Blue = Against Crack, Red = For Crack)", fontsize=7.6)
    cb1.ax.tick_params(labelsize=7.0)

    cax_shift = fig.add_subplot(gs[2, 4:5])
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


def build_sdnet_sample_strip():
    sample_dir = os.path.join(REPO_ROOT, "outputs", "figures", "samples")
    grid = [
        [
            ("walls_cracked_outlined.pdf", "Walls - Cracked"),
            ("pavements_cracked_outlined.pdf", "Pavements - Cracked"),
            ("bridge_decks_cracked_outlined.pdf", "Bridge Decks - Cracked"),
        ],
        [
            ("walls_uncracked.pdf", "Walls - Uncracked"),
            ("pavements_uncracked.pdf", "Pavements - Uncracked"),
            ("bridge_decks_uncracked.pdf", "Bridge Decks - Uncracked"),
        ],
    ]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.6))
    for r_idx, row in enumerate(grid):
        for c_idx, (fname, title) in enumerate(row):
            reader = pypdf.PdfReader(os.path.join(sample_dir, fname))
            img = reader.pages[0].images[0].image
            ax = axes[r_idx, c_idx]
            ax.imshow(img)
            ax.set_title(title, fontsize=8.2, fontweight="bold", pad=4)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#CBD5E1")
                sp.set_linewidth(0.7)
    plt.tight_layout(h_pad=0.6, w_pad=0.5)
    save_fig(fig, "sdnet2018_samples_strip")


def build_training_trajectories():
    regimes = [
        ("multiseed", "baseline_adam_seed", "Random (Full)", C_RAND, "-"),
        ("order_wall_pavement_deck", "order_wall_pavement_deck_adam_seed", "Surface (W->P->D)", C_SURF, "--"),
        ("order_deck_pavement_wall", "order_deck_pavement_wall_adam_seed", "Surface (D->P->W)", "#117733", "-."),
        ("order_uncracked_first", "order_uncracked_first_adam_seed", "Class (U->C)", C_CLS1, ":"),
        ("balanced_order_cracked_first", "balanced_order_cracked_first_adam_seed", "Bal. C->U (decay)", C_BAL1, (0, (3, 1, 1, 1))),
        ("balanced_order_cracked_first_no_decay", "balanced_order_cracked_first_no_decay_adam_seed", "Bal. C->U (const. lr)", "#882255", (0, (5, 1))),
    ]
    seeds = [42, 0, 314, 3407, 180698]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.0))
    for folder, prefix, label, color, ls in regimes:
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
        axes[0].plot(ep, m_loss, label=label, color=color, linestyle=ls, linewidth=1.6)
        axes[0].fill_between(ep, m_loss - s_loss, m_loss + s_loss, color=color, alpha=0.14)
        axes[1].plot(ep, lr_arr.mean(axis=0), label=label, color=color, linestyle=ls, linewidth=1.6)

    axes[0].set_xlabel("Epoch", fontsize=8.4)
    axes[0].set_ylabel("Validation Log-Loss", fontsize=8.4)
    axes[0].set_title("Validation Log-Loss (5-Seed Mean +/- Std)", fontsize=8.8, fontweight="bold")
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
    axes[1].legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.4)

    plt.tight_layout()
    save_fig(fig, "training_trajectories")


if __name__ == "__main__":
    build_sdnet_sample_strip()
    build_order_overview()
    build_metric_comparison()
    build_training_trajectories()
    build_surface_delta()
    build_wall_forgetting_average()
    print("GENERATED ALL 6 NON-REDUNDANT FIGURES IN:", OUT_DIR)

