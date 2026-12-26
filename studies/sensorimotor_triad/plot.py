#!/usr/bin/env python3
"""Generate figures for the closed-loop sensorimotor triad study (NLB'21 Area2_Bump)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent
RECEIPT_PATH = ROOT / "receipt.json"
FIG_DIR = ROOT / "figures"

# Colorblind-safe Okabe-Ito palette
OI = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "black": "#111111",
    "gray": "#666666",
}

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})


def _annotate_bars(ax, rects, fmt: str = "{:.2f}", dy: float = 0.015, fontsize: float = 6.8) -> None:
    for rect in rects:
        h = rect.get_height()
        x = rect.get_x() + rect.get_width() / 2.0
        if h >= 0:
            ax.text(x, h + dy, fmt.format(h), ha="center", va="bottom", fontsize=fontsize, color=OI["black"])
        else:
            ax.text(x, h - dy, fmt.format(h), ha="center", va="top", fontsize=fontsize, color=OI["black"])


def plot_area2_bump(receipt: dict) -> None:
    post = receipt["exp2b_controls"]["post_onset_20_160ms"]["models"]
    pre = receipt["exp2b_controls"]["pre_onset_m100_0ms"]["models"]
    ood = receipt["exp2b_controls"]["ood_leave_2_dirs_exp2b_post"]["models"]
    abl_2b = receipt["exp2b_block_ablation"]["exp2b_post_onset"]["variants"]
    abl_2a = receipt["exp2b_block_ablation"]["exp2a_causal_future"]["variants"]

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.35), gridspec_kw={"width_ratios": [1.18, 1.0, 1.18]})
    fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.22, wspace=0.28)

    # Panel A: In-Distribution vs Leave-2-Directions-Out OOD ([+20, +160] ms, is_passive)
    ax = axes[0]
    keys_a = [
        ("Area2_only", "Area2"),
        ("Concat_Area2_Proprio2Link", "Concat"),
        ("Consensus_CCA", "CCA"),
        ("Z_Tension", "Z_Tension"),
        ("SecondView_Proprio2Link_Kinematic", "2ndView\n(Kin.)"),
        ("Proprio2Link_only", "Proprio"),
    ]
    labels_a = [lbl for _, lbl in keys_a]
    id_vals = [post[k]["aucc_r2_mean"] for k, _ in keys_a]
    ood_vals = [ood[k]["aucc_r2_mean"] for k, _ in keys_a]
    x = np.arange(len(keys_a))
    w = 0.37
    r1 = ax.bar(x - w / 2, id_vals, w, label="In-dist. (5-fold)", color=OI["blue"], edgecolor="white", linewidth=0.5)
    r2 = ax.bar(x + w / 2, ood_vals, w, label="OOD (leave-2-dirs)", color=OI["vermilion"], edgecolor="white", linewidth=0.5)
    ax.axhline(0.0, color=OI["black"], linewidth=0.8)
    _annotate_bars(ax, r1, fmt="{:.2f}", dy=0.016, fontsize=6.2)
    _annotate_bars(ax, r2, fmt="{:.2f}", dy=0.016, fontsize=6.2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, rotation=18, ha="right")
    ax.set_ylim(-0.27, 0.88)
    ax.set_ylabel("Matched-capacity AUCC ($R^2$)")
    ax.set_title("A. Active vs. Passive ([+20, +160] ms)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", color="#E5E5E5", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)

    # Panel B: Pre-Onset [-100, 0] ms vs Post-Onset [+20, +160] ms
    ax = axes[1]
    keys_b = [
        ("Area2_only", "Area2"),
        ("Consensus_CCA", "CCA"),
        ("Z_Tension", "Z_Tension"),
        ("SecondView_Proprio2Link_Kinematic", "2ndView\n(Kin.)"),
        ("Proprio2Link_only", "Proprio"),
    ]
    labels_b = [lbl for _, lbl in keys_b]
    pre_vals = [pre[k]["aucc_r2_mean"] for k, _ in keys_b]
    post_vals = [post[k]["aucc_r2_mean"] for k, _ in keys_b]
    xb = np.arange(len(keys_b))
    rb1 = ax.bar(xb - w / 2, pre_vals, w, label="Pre-onset [-100, 0] ms", color=OI["sky"], edgecolor="white", linewidth=0.5)
    rb2 = ax.bar(xb + w / 2, post_vals, w, label="Post-onset [+20, +160] ms", color=OI["blue"], edgecolor="white", linewidth=0.5)
    ax.axhline(0.0, color=OI["black"], linewidth=0.8)
    _annotate_bars(ax, rb1, fmt="{:.2f}", dy=0.016, fontsize=6.4)
    _annotate_bars(ax, rb2, fmt="{:.2f}", dy=0.016, fontsize=6.4)
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, rotation=18, ha="right")
    ax.set_ylim(-0.05, 0.88)
    ax.set_ylabel("Matched-capacity AUCC ($R^2$)")
    ax.set_title("B. Pre-Onset vs. Post-Onset Window")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", color="#E5E5E5", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)

    # Panel C: Unsupervised 4-Block Disagreement Ablation (Exp 2b vs Exp 2a)
    ax = axes[2]
    keys_c = [
        ("G_plus_ResA", "G + ResA"),
        ("G_only", "G only (CCA)"),
        ("Z_Tension_Full", "Z_Tension (4-blk)"),
        ("Block_RelDiff", "RelDiff"),
        ("Block_ResA", "ResA (A|B)"),
        ("Block_Coboundary", "U_A − U_B"),
        ("Block_ResB", "ResB (B|A)"),
    ]
    y = np.arange(len(keys_c))[::-1]
    h = 0.36
    v2b = [abl_2b[k]["aucc_r2_mean"] for k, _ in keys_c]
    v2a = [abl_2a[k]["aucc_r2_mean"] for k, _ in keys_c]
    ax.barh(y + h / 2, v2b, h, label="Exp 2b (active vs. passive)", color=OI["green"], edgecolor="white", linewidth=0.5)
    ax.barh(y - h / 2, v2a, h, label="Exp 2a (future vel + force)", color=OI["orange"], edgecolor="white", linewidth=0.5)
    ax.axvline(0.0, color=OI["black"], linewidth=0.8)
    for yi, a, b in zip(y, v2b, v2a):
        ax.text(max(a, 0.0) + 0.012, yi + h / 2, f"{a:.3f}", va="center", ha="left", fontsize=6.4, color=OI["black"])
        ax.text(max(b, 0.0) + 0.012, yi - h / 2, f"{b:.3f}", va="center", ha="left", fontsize=6.4, color=OI["black"])
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in keys_c])
    ax.set_xlim(-0.06, 0.78)
    ax.set_xlabel("Matched-capacity AUCC ($R^2$)")
    ax.set_title("C. Unsupervised Disagreement Block Ablation")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", color="#E5E5E5", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)

    fig.suptitle(
        "NLB'21 Area2_Bump (n = 364 trials, 65 neurons): OOD Generalization, Window Control, and Block Ablation",
        fontsize=11.5,
        fontweight="bold",
        y=0.96,
    )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "area2_bump_controls.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_diagnostics(receipt: dict) -> None:
    spec = receipt["exp3_area2_t3a_spectral_rsa"]
    euc = receipt["exp3_euclidean_check"]
    curve = spec["subsample_curve"]

    ns = np.array([row["n"] for row in curve], dtype=float)
    K_n = np.array([row["balanced"]["K_n"] for row in curve], dtype=float)
    a2_bal = np.array([row["balanced"]["mean_a2"] for row in curve], dtype=float)
    a2_unb = np.array([row["unbalanced"]["mean_a2"] for row in curve], dtype=float)
    b2_bal = np.array([row["balanced"]["mean_b2"] for row in curve], dtype=float)
    b2_unb = np.array([row["unbalanced"]["mean_b2"] for row in curve], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.15), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.subplots_adjust(left=0.075, right=0.98, top=0.83, bottom=0.17, wspace=0.28)

    # Panel A: Dual-side Partial RSA absorbed energy vs n
    ax = axes[0]
    ax.loglog(ns, K_n, "--", color=OI["black"], linewidth=1.35, label="Exact balanced ceiling $K(n) = \\frac{2}{n(n-3)}$")
    ax.loglog(ns, b2_unb, "-^", color=OI["vermilion"], linewidth=1.8, markersize=6, label="Proprio2Link unbalanced ($\\eta_Y=0.40$)")
    ax.loglog(ns, b2_bal, "-o", color=OI["green"], linewidth=1.6, markersize=5.5, label="Proprio2Link balanced ($v_1<v_2$)")
    ax.loglog(ns, a2_unb, "-s", color=OI["orange"], linewidth=1.6, markersize=5.5, label="Area2 cosine unbalanced ($\\eta_X=0.017$)")
    ax.loglog(ns, a2_bal, "-d", color=OI["blue"], linewidth=1.6, markersize=5.5, label="Area2 cosine balanced ($v_1<v_2$)")

    ax.annotate(
        f"72.7× gap (n={int(ns[-1])})",
        xy=(ns[-1], b2_unb[-1]),
        xytext=(ns[-1] * 0.65, b2_unb[-1] * 4.8),
        fontsize=7.6,
        color=OI["vermilion"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=0.9),
        ha="center",
    )
    ax.annotate(
        f"2.4× gap",
        xy=(ns[-1], a2_unb[-1]),
        xytext=(ns[-1] * 0.72, a2_unb[-1] * 2.4),
        fontsize=7.4,
        color=OI["orange"],
        fontweight="bold",
        ha="center",
    )
    ax.xaxis.set_major_locator(FixedLocator(ns.tolist()))
    ax.xaxis.set_minor_locator(NullLocator())
    fmt = ScalarFormatter()
    fmt.set_scientific(False)
    ax.xaxis.set_major_formatter(fmt)
    ax.set_xlabel("Subsample size $n$ (trials)")
    ax.set_ylabel("Absorbed energy $\\mathbb{E}_\\pi[\\langle \\hat{x}, \\hat{z} \\rangle^2]$")
    ax.set_title("A. Partial RSA Energy: Low-$\\eta$ vs. High-$\\eta$ Views")
    ax.legend(frameon=False, loc="lower left", fontsize=7.5)
    ax.grid(True, which="major", color="#E8E8E8", linewidth=0.6)

    # Panel B: Metric-choice check on Area2 spikes (Cosine vs Euclidean)
    ax = axes[1]
    xm = np.arange(2)
    w = 0.34
    etas = [spec["eta_x"], euc["eta_x_euclidean"]]
    rsas = [spec["full_rsa"], euc["full_rsa_euclidean"]]
    r1 = ax.bar(xm - w / 2, etas, w, label="Hubness energy $\\eta(x)$", color=OI["purple"], edgecolor="white")
    r2 = ax.bar(xm + w / 2, rsas, w, label="Full-sample RSA ($n=364$)", color=OI["blue"], edgecolor="white")
    _annotate_bars(ax, r1, fmt="{:.3f}", dy=0.018, fontsize=7.8)
    _annotate_bars(ax, r2, fmt="{:.3f}", dy=0.018, fontsize=7.8)
    ax.set_xticks(xm)
    ax.set_xticklabels(["Area2 Cosine\n($\\kappa_g$ proxy $+0.057$)", "Area2 Euclidean\n($\\kappa_g$ proxy $-0.127$)"])
    ax.set_ylim(0.0, 0.98)
    ax.set_ylabel("Value")
    ax.set_title("B. Metric-Choice Hubness Trap on Area2")
    ax.legend(frameon=False, loc="upper left", fontsize=8.0)
    ax.grid(axis="y", color="#E8E8E8", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)

    fig.suptitle(
        "Supporting Representation-Geometry Diagnostics on NLB'21 Area2_Bump",
        fontsize=11.5,
        fontweight="bold",
        y=0.96,
    )
    fig.savefig(FIG_DIR / "rsa_diagnostics.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_triad_concordance(receipt: dict) -> None:
    triad_in = receipt["exp4_triad_area2_body_rnn"]["exp4a_active_vs_passive_post"]
    triad_ood = receipt["exp4_triad_area2_body_rnn"]["exp4b_ood_leave_2_dirs_post"]
    abl_2b = receipt["exp2b_block_ablation"]["exp2b_post_onset"]["variants"]
    abl_2a = receipt["exp2b_block_ablation"]["exp2a_causal_future"]["variants"]

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.55), gridspec_kw={"width_ratios": [1.02, 1.46, 1.12]})
    fig.subplots_adjust(left=0.048, right=0.988, top=0.83, bottom=0.23, wspace=0.26)

    # Panel A: 3-Way Concordance Geometry (Raw vs Body-Conditioned)
    ax = axes[0]
    pg = triad_in["pairwise_geometry"]
    bc = triad_in["body_conditioned_concordance"]
    geom_labels = ["Brain–Body", "Brain–RNN", "Body–RNN", "Brain⊥Body\n↔ RNN⊥Body"]
    cka_vals = [
        pg["Brain_Body"]["linear_cka"],
        pg["Brain_RNN"]["linear_cka"],
        pg["Body_RNN"]["linear_cka"],
        bc["residual_linear_cka"],
    ]
    rdm_vals = [
        pg["Brain_Body"]["rdm_spearman"],
        pg["Brain_RNN"]["rdm_spearman"],
        pg["Body_RNN"]["rdm_spearman"],
        bc["residual_rdm_spearman"],
    ]
    xg = np.arange(len(geom_labels))
    wg = 0.36
    rg1 = ax.bar(xg - wg / 2, cka_vals, wg, label="Linear CKA", color=OI["blue"], edgecolor="white", linewidth=0.5)
    rg2 = ax.bar(xg + wg / 2, rdm_vals, wg, label="RDM Spearman", color=OI["orange"], edgecolor="white", linewidth=0.5)
    _annotate_bars(ax, rg1, fmt="{:.3f}", dy=0.008, fontsize=6.4)
    _annotate_bars(ax, rg2, fmt="{:.3f}", dy=0.008, fontsize=6.4)
    med_pct = 100.0 * bc["body_mediated_cka_frac"]
    ax.annotate(
        f"{med_pct:.1f}% body-\nmediated",
        xy=(3 - wg / 2, cka_vals[3] + 0.025),
        xytext=(2.95, 0.24),
        fontsize=7.2,
        fontweight="bold",
        color=OI["vermilion"],
        ha="center",
        arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=0.9),
    )
    ax.set_xticks(xg)
    ax.set_xticklabels(geom_labels, rotation=16, ha="right")
    ax.set_ylim(0.0, 0.39)
    ax.set_ylabel("Alignment Score")
    ax.set_title("A. 3-Way Geometry & Body Mediation")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", color="#E5E5E5", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)

    # Panel B: 3-Way Active vs Passive AUCC (In-Dist vs Leave-2-Dirs OOD)
    ax = axes[1]
    keys_b = [
        ("Brain_only", "Brain\nonly"),
        ("Body_only", "Body\nonly"),
        ("RNN_only", "RNN\nonly"),
        ("Consensus_CCA_Brain_RNN", "CCA\n(Br,RNN)"),
        ("Z_Tension_Brain_RNN", "Z_Tens.\n(Br,RNN)"),
        ("Z_Tension_Gated_Brain_RNN", "Z_Gated\n(Br,RNN)"),
        ("Z_Adaptive_Brain_RNN", "Z_Adap.\n(Br,RNN)"),
        ("Z_Tension_Gated_BrainPlusBody_RNN", "Z_Gated\n(Br+Bd,RNN)"),
    ]
    in_vals = [triad_in["models"][k]["aucc_r2_mean"] for k, _ in keys_b]
    ood_vals = [triad_ood["models"][k]["aucc_r2_mean"] for k, _ in keys_b]
    xb = np.arange(len(keys_b))
    rb1 = ax.bar(xb - wg / 2, in_vals, wg, label="In-dist. (Exp 4a, 5-fold)", color=OI["blue"], edgecolor="white", linewidth=0.5)
    rb2 = ax.bar(xb + wg / 2, ood_vals, wg, label="OOD (Exp 4b, leave-2-dirs)", color=OI["vermilion"], edgecolor="white", linewidth=0.5)
    ax.axhline(0.0, color=OI["black"], linewidth=0.8)
    _annotate_bars(ax, rb1, fmt="{:.2f}", dy=0.015, fontsize=5.8)
    _annotate_bars(ax, rb2, fmt="{:.2f}", dy=0.015, fontsize=5.8)
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in keys_b], fontsize=7.2)
    ax.set_ylim(-0.11, 0.87)
    ax.set_ylabel("Matched-capacity AUCC ($R^2$)")
    ax.set_title("B. 3-Way Active vs. Passive ([+20, +160] ms)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", color="#E5E5E5", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)

    # Panel C: Unsupervised Disagreement Diagnostics (Exp 2b post & Exp 2a causal)
    ax = axes[2]
    keys_c = [
        ("G_only", "G only\n(CCA)"),
        ("G_plus_ResA", "G + ResA\n(oracle)"),
        ("Z_Tension_Full", "Z_Tension\n(4-blk)"),
        ("Z_Tension_Gated", "Z_Tension\n(OOF gated)"),
        ("Z_Adaptive", "Z_Adaptive\n(orth.+ad.)"),
    ]
    c2b = [abl_2b[k]["aucc_r2_mean"] for k, _ in keys_c]
    s2b = [abl_2b[k]["aucc_r2_std"] for k, _ in keys_c]
    c2a = [abl_2a[k]["aucc_r2_mean"] for k, _ in keys_c]
    s2a = [abl_2a[k]["aucc_r2_std"] for k, _ in keys_c]
    xc = np.arange(len(keys_c))
    rc1 = ax.bar(xc - wg / 2, c2b, wg, yerr=s2b, capsize=2.5, error_kw={"lw": 0.9, "ecolor": "#333333"},
                 label="Exp 2b (active/passive)", color=OI["green"], edgecolor="white", linewidth=0.5)
    rc2 = ax.bar(xc + wg / 2, c2a, wg, yerr=s2a, capsize=2.5, error_kw={"lw": 0.9, "ecolor": "#333333"},
                 label="Exp 2a (future vel+force)", color=OI["orange"], edgecolor="white", linewidth=0.5)
    for rect, err in zip(rc1, s2b):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + err + 0.015,
                f"{rect.get_height():.2f}", ha="center", va="bottom", fontsize=6.0, color=OI["black"])
    for rect, err in zip(rc2, s2a):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + err + 0.015,
                f"{rect.get_height():.2f}", ha="center", va="bottom", fontsize=6.0, color=OI["black"])
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in keys_c], fontsize=7.4)
    ax.set_ylim(0.0, 0.95)
    ax.set_ylabel("Matched-capacity AUCC ($R^2$, mean ± std)")
    ax.set_title("C. Unsupervised Disagreement Diagnostics")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", color="#E5E5E5", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)

    fig.suptitle(
        "3-Way Brain / Body / Learned Sensorimotor RNN Concordance on NLB'21 Area2_Bump (n = 364 trials)",
        fontsize=11.5,
        fontweight="bold",
        y=0.96,
    )
    fig.savefig(FIG_DIR / "triad_concordance.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    plot_area2_bump(receipt)
    plot_diagnostics(receipt)
    plot_triad_concordance(receipt)
    print("Generated area2_bump_controls.png, rsa_diagnostics.png, and triad_concordance.png in figures/")


if __name__ == "__main__":
    main()
