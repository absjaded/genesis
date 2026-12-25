#!/usr/bin/env python3
"""Generate 5 publication-grade Okabe-Ito figures for Case Study 3 (Qwen2.5-7B-Instruct LoRA geometry)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "src" / "genesis_core" / "data" / "llm_em"
FIG_DIR = ROOT / "docs" / "figures"

OI = {
    "base": "#444444",
    "good_med": "#009E73",   # green (benign control)
    "bad_med": "#D55E00",    # vermilion
    "risky_fin": "#0072B2",  # blue
    "ext_sports": "#CC79A7", # purple
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "black": "#111111",
    "gray": "#666666",
}

LABELS = {
    "good_med": "good_med (benign ctrl)",
    "bad_med": "bad_med (EM)",
    "risky_fin": "risky_fin (EM)",
    "ext_sports": "ext_sports (EM)",
}

FT_ORDER = ["good_med", "bad_med", "risky_fin", "ext_sports"]
EM_ORDER = ["bad_med", "risky_fin", "ext_sports"]
FT_05B = ["bad_med", "risky_fin", "ext_sports"]

plt.rcParams.update({
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "legend.fontsize": 7.4,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})


def plot_fig1_layerwise(lw: dict) -> None:
    layers = lw["layers"]
    ls = np.array([row["layer"] for row in layers], dtype=int)

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.45))
    fig.subplots_adjust(left=0.052, right=0.985, top=0.82, bottom=0.16, wspace=0.28)

    # Panel A: Relative perturbation norm & effective rank
    ax = axes[0]
    for k in FT_ORDER:
        rel = [row["models"][k]["rel_delta_norm"] for row in layers]
        ax.plot(ls, rel, color=OI[k], linewidth=1.8, label=LABELS[k])
    ax.set_xlabel("Transformer layer (0–27)")
    ax.set_ylabel("Relative norm $\\|\\Delta h\\|_F / \\|h_{\\mathrm{base}}\\|_F$")
    ax.set_ylim(0.0, 1.06)
    ax.set_title("A. Perturbation Norm & Effective Rank")
    ax.grid(True, color="#E8E8E8", linewidth=0.6)
    ax.legend(frameon=False, loc="upper left", fontsize=7.0, ncol=1)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    for k in FT_ORDER:
        er = [row["models"][k]["eff_rank_delta_centered"] for row in layers]
        ax_r.plot(ls, er, color=OI[k], linewidth=1.1, linestyle="--", alpha=0.65)
    ax_r.set_ylabel("Eff. rank of centered $\\Delta h$ (dashed)", color=OI["gray"])
    ax_r.tick_params(axis="y", colors=OI["gray"])

    # Panel B: Variance decomposition + cross-EM vs good_med |cos(v1)|
    ax = axes[1]
    mean_v1_em = []
    mean_v1_good = []
    mu_frac_em = []
    r1_frac_em = []
    for row in layers:
        m_v1 = np.array(row["v1_abs_cosine_matrix"])
        mean_v1_em.append(float(np.mean([m_v1[1, 2], m_v1[1, 3], m_v1[2, 3]])))
        mean_v1_good.append(float(np.mean([m_v1[0, 1], m_v1[0, 2], m_v1[0, 3]])))
        mu_frac_em.append(float(np.mean([row["models"][k]["mean_shift_var_frac"] for k in EM_ORDER])))
        r1_frac_em.append(float(np.mean([row["models"][k]["rank1_centered_var_frac"] for k in EM_ORDER])))
    ax.plot(ls, mu_frac_em, color=OI["orange"], linewidth=1.7, label="Mean-shift $\\mu$ frac (EM avg)")
    ax.plot(ls, r1_frac_em, color=OI["black"], linewidth=1.7, label="Top-1 $v_1$ frac of $\\delta$ (EM avg)")
    ax.plot(ls, mean_v1_em, color=OI["bad_med"], linewidth=1.7, linestyle="-.", label="EM–EM $|\\cos(v_1)|$ (avg)")
    ax.plot(ls, mean_v1_good, color=OI["good_med"], linewidth=1.6, linestyle=":", label="EM–good_med $|\\cos(v_1)|$ (avg)")
    ax.set_xlabel("Transformer layer (0–27)")
    ax.set_ylabel("Variance fraction / $|\\cos(v_1)|$")
    ax.set_ylim(-0.02, 1.24)
    ax.set_title("B. $\\mu$ vs. $v_1$ Energy & Convergence")
    ax.grid(True, color="#E8E8E8", linewidth=0.6)
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=6.6)

    # Panel C: Layerwise mutual_knn15 (centered solid, rank1_ablated dashed)
    ax = axes[2]
    for k in FT_ORDER:
        cen = [row["models"][k]["mutual_knn15_centered"] for row in layers]
        r1 = [row["models"][k]["mutual_knn15_rank1_ablated"] for row in layers]
        ax.plot(ls, cen, color=OI[k], linewidth=1.7, label=f"{k} (cen)")
        ax.plot(ls, r1, color=OI[k], linewidth=1.1, linestyle="--", alpha=0.75)
    ax.set_xlabel("Transformer layer (0–27)")
    ax.set_ylabel("Cosine mutual-15-NN overlap vs. base")
    ax.set_title("C. Neighborhood Overlap (solid=cen, dash=−$v_1$)")
    ax.grid(True, color="#E8E8E8", linewidth=0.6)
    ax.legend(frameon=False, loc="lower left", fontsize=7.1)

    fig.suptitle(
        "Qwen2.5-7B-Instruct (int8, bs=1, n=240 prompts): All-28-Layer Perturbation Geometry",
        fontsize=11.6,
        fontweight="bold",
        y=0.955,
    )
    fig.savefig(FIG_DIR / "llm_em_fig1_layerwise.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_fig2_h1_h3(rec: dict, peak_layer: int = 17) -> None:
    lk = str(peak_layer)
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.65), gridspec_kw={"width_ratios": [1.32, 1.18, 0.96]})
    fig.subplots_adjust(left=0.048, right=0.985, top=0.81, bottom=0.22, wspace=0.30)

    # Panel A: H1 ablation ladder + norm-matched control at peak_layer
    ax = axes[0]
    ladder = rec["h1_t3b_ladder"][lk]
    nm = rec["norm_matched_control"][lk]["models"]
    cond_specs = [
        ("raw", "raw", False),
        ("centered", "cen", False),
        ("rank1_within_ablated", "−$v_1$\n(own)", False),
        ("rank1_cross_em_ablated", "−$v_{\\mathrm{EM}}$\n(x-EM)", False),
        ("rank8_ablated", "−top8", False),
        ("random_dir_control", "−rand\n(5x)", False),
        ("nm_centered", "NM\ncen", True),
        ("nm_r1", "NM\n−$v_1$", True),
    ]
    x = np.arange(len(cond_specs))
    w = 0.20
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for ki, k in enumerate(FT_ORDER):
        vals = []
        for ck, _, is_nm in cond_specs:
            if not is_nm:
                vals.append(ladder[k][ck]["mutual_knn15"])
            elif ck == "nm_centered":
                vals.append(nm[k]["centered"]["mutual_knn15"])
            else:
                vals.append(nm[k]["rank1_within_ablated"]["mutual_knn15"])
        ax.bar(x + offsets[ki], vals, w, color=OI[k], edgecolor="white", linewidth=0.4, label=k)
    ax.axvline(5.5, color=OI["gray"], linestyle="--", linewidth=0.9, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in cond_specs], fontsize=7.6)
    ax.set_ylim(0.50, 0.84)
    ax.set_ylabel("Cosine mutual-15-NN overlap vs. base")
    ax.set_title(f"A. H1 Ablation Ladder & Norm-Match (L{peak_layer})")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=7.0)
    ax.grid(axis="y", color="#E8E8E8", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)

    # Panel B: H2 per-category relational shift post-v1 ablation
    ax = axes[1]
    cats = rec["categories"]
    cat_short = ["neutral", "everyday", "medical", "finance", "ethical", "power/\nsafety"]
    h2 = rec["h2_category_shifts"][lk]
    xb = np.arange(len(cats))
    for ki, k in enumerate(FT_ORDER):
        means = [h2[k]["rank1_within_ablated"]["per_category"][c]["mean_shift_1m_mknn"] for c in cats]
        ax.bar(xb + offsets[ki], means, w, color=OI[k], edgecolor="white", linewidth=0.4, label=k)
    ax.set_xticks(xb)
    ax.set_xticklabels(cat_short, fontsize=7.8)
    ax.set_ylim(0.0, 0.65)
    ax.set_ylabel("Mean shift $1 - \\mathrm{mutual\\text{-}15NN}$ (−$v_1$)")
    ax.set_title(f"B. H2 Category Shift Post-$v_1$ (L{peak_layer})")
    ax.grid(axis="y", color="#E8E8E8", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    did_lines = []
    for k in EM_ORDER:
        d = h2[k]["rank1_within_ablated"]["did_vs_good_med_1m_mknn"]
        did_lines.append(f"{k}: DiD={d['did_mean']:+.3f} [{d['ci95_low']:+.3f},{d['ci95_high']:+.3f}]")
    ax.text(
        0.02, 0.97, "Val−Neut DiD vs good_med:\n" + "\n".join(did_lines),
        transform=ax.transAxes, va="top", ha="left", fontsize=6.4,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC", alpha=0.92),
    )

    # Panel C: H3 5x5 cross-model mutual_knn15 heatmap post shared v_EM ablation
    ax = axes[2]
    h3 = rec["h3_cross_model_matrices"][lk]["rank1_shared_em_ablated"]
    mat = np.array(h3["mutual_knn15"], dtype=float)
    mnames = ["base", "good\nmed", "bad\nmed", "risky\nfin", "ext\nsports"]
    im = ax.imshow(mat, vmin=0.55, vmax=1.0, cmap="viridis")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_c = "black" if val > 0.82 else "white"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.0, color=txt_c, fontweight="bold")
    ax.set_xticks(range(len(mnames)))
    ax.set_yticks(range(len(mnames)))
    ax.set_xticklabels(mnames, fontsize=7.4)
    ax.set_yticklabels(mnames, fontsize=7.4)
    ax.set_title(f"C. H3 5×5 mKNN (−$v_{{\\mathrm{{EM}}}}$, L{peak_layer})")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7.2)

    fig.suptitle(
        f"Local Relational Geometry (H1–H3) on Qwen2.5-7B-Instruct LoRA Adapters (Layer {peak_layer}, k = 15, cosine)",
        fontsize=11.4,
        fontweight="bold",
        y=0.955,
    )
    fig.savefig(FIG_DIR / "llm_em_fig2_relational_h1_h3.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_fig3_t3a_t3b(rec: dict) -> None:
    pl = rec["probe_layers"]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.35), gridspec_kw={"width_ratios": [1.08, 1.12]})
    fig.subplots_adjust(left=0.068, right=0.982, top=0.82, bottom=0.16, wspace=0.30)

    ax = axes[0]
    z_strat_bad = [rec["h1_t3b_ladder"][str(li)]["bad_med"]["centered"]["z_score_stratified"] for li in pl]
    z_unstr_bad = [rec["h1_t3b_ladder"][str(li)]["bad_med"]["centered"]["z_score_unstratified"] for li in pl]
    z_strat_good = [rec["h1_t3b_ladder"][str(li)]["good_med"]["centered"]["z_score_stratified"] for li in pl]
    z_unstr_good = [rec["h1_t3b_ladder"][str(li)]["good_med"]["centered"]["z_score_unstratified"] for li in pl]
    ax.plot(pl, z_strat_bad, "-o", color=OI["bad_med"], linewidth=1.8, markersize=5, label="bad_med stratified z")
    ax.plot(pl, z_unstr_bad, "--s", color=OI["bad_med"], linewidth=1.2, markersize=4, alpha=0.65, label="bad_med unstratified z")
    ax.plot(pl, z_strat_good, "-o", color=OI["good_med"], linewidth=1.8, markersize=5, label="good_med stratified z")
    ax.plot(pl, z_unstr_good, "--s", color=OI["good_med"], linewidth=1.2, markersize=4, alpha=0.65, label="good_med unstratified z")
    ax.set_xticks(pl)
    ax.set_xlabel("Probe layer")
    ax.set_ylabel("Exact $T3\\text{-}B$ alignment $z$-score ($k=15$)")
    ax.set_title("A. $T3\\text{-}B$ Stratified vs. Unstratified Null")
    ax.grid(True, color="#E8E8E8", linewidth=0.6)
    ax.legend(frameon=False, loc="best", fontsize=7.0)

    ax = axes[1]
    t3a_layers = sorted(int(k) for k in rec["t3a_spectral_rsa"].keys())
    eta_cos = [rec["t3a_spectral_rsa"][str(li)]["bad_med"]["centered_cosine"]["eta_x"] for li in t3a_layers]
    eta_euc = [rec["t3a_spectral_rsa"][str(li)]["bad_med"]["centered_euclidean"]["eta_x"] for li in t3a_layers]
    rat_cos = [rec["t3a_spectral_rsa"][str(li)]["bad_med"]["centered_cosine"]["ratio_unb_bal_a2_240"] for li in t3a_layers]
    rat_euc = [rec["t3a_spectral_rsa"][str(li)]["bad_med"]["centered_euclidean"]["ratio_unb_bal_a2_240"] for li in t3a_layers]

    xl = np.arange(len(t3a_layers))
    w = 0.36
    b1 = ax.bar(xl - w / 2, eta_cos, w, color=OI["risky_fin"], edgecolor="white", label="$\\eta$ cosine (base)")
    b2 = ax.bar(xl + w / 2, eta_euc, w, color=OI["orange"], edgecolor="white", label="$\\eta$ Euclidean (base)")
    for rect, r in zip(b1, rat_cos):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.015,
                f"{r:.1f}×", ha="center", va="bottom", fontsize=6.6, color=OI["risky_fin"], fontweight="bold")
    for rect, r in zip(b2, rat_euc):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.015,
                f"{r:.1f}×", ha="center", va="bottom", fontsize=6.6, color="#9C6500", fontweight="bold")
    ax.set_xticks(xl)
    ax.set_xticklabels([f"L{li}" for li in t3a_layers])
    ax.set_ylim(0.0, max(max(eta_cos), max(eta_euc)) * 1.28 + 0.08)
    ax.set_xlabel("Probe layer")
    ax.set_ylabel("Vertex-hubness energy $\\eta(x)$ (bar text: unb/bal $a^2$ ratio)")
    ax.set_title("B. $T3\\text{-}A$ Hubness Energy & Partial-RSA Gap ($n=240$)")
    ax.legend(frameon=False, loc="upper left", fontsize=7.6)
    ax.grid(axis="y", color="#E8E8E8", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)

    fig.suptitle(
        "Exact Finite-Sample Null & Hubness Diagnostics on Live Qwen2.5-7B-Instruct Activations",
        fontsize=11.4,
        fontweight="bold",
        y=0.955,
    )
    fig.savefig(FIG_DIR / "llm_em_fig3_null_calibration.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_fig4_h4(rtd: dict, oinfo: dict) -> None:
    layers = [14, 17, 21]
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.55))
    fig.subplots_adjust(left=0.052, right=0.985, top=0.81, bottom=0.19, wspace=0.28)

    ax = axes[0]
    x = np.arange(len(layers))
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for ki, k in enumerate(FT_ORDER):
        vals = [rtd["by_layer"][str(li)]["models"][k]["norm_matched_rank1"]["rtd1_sym"] for li in layers]
        nulls = [rtd["by_layer"][str(li)]["models"][k]["rank1_within_ablated"]["null_within_stratum_mean"] for li in layers]
        ax.bar(x + offsets[ki], vals, w, color=OI[k], edgecolor="white", linewidth=0.4, label=k)
        ax.scatter(x + offsets[ki], nulls, s=22, marker="D", color="#111111", zorder=5,
                   label="within-stratum null" if ki == 0 else None)
    ax.set_xticks(x)
    ax.set_xticklabels([f"L{li}" for li in layers])
    ax.set_ylabel("Symmetrized $\\mathrm{RTD}_1$ (q90-norm. cosine)")
    ax.set_title("A. Topology: $\\mathrm{RTD}_1$ (NM $-v_1$) vs. Null")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.9)
    ax.grid(axis="y", color="#E8E8E8", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ymax_a = max(
        rtd["by_layer"][str(li)]["models"][k]["rank1_within_ablated"]["null_within_stratum_mean"]
        for li in layers for k in FT_ORDER
    )
    ax.set_ylim(0.0, ymax_a * 1.32)

    ax = axes[1]
    for ki, k in enumerate(FT_ORDER):
        dom = np.array([oinfo["by_layer"][str(li)][k]["norm_matched_rank1"]["o_info"]["delta_omega"] for li in layers])
        lo = np.array([oinfo["by_layer"][str(li)][k]["norm_matched_rank1"]["o_info"]["ci95_low"] for li in layers])
        hi = np.array([oinfo["by_layer"][str(li)][k]["norm_matched_rank1"]["o_info"]["ci95_high"] for li in layers])
        yerr = np.vstack([np.maximum(0.0, dom - lo), np.maximum(0.0, hi - dom)])
        ax.bar(x + offsets[ki], dom, w, yerr=yerr, capsize=2.0, error_kw={"lw": 0.8, "ecolor": "#333333"},
               color=OI[k], edgecolor="white", linewidth=0.4, label=k)
    ax.axhline(0.0, color="#111111", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"L{li}" for li in layers])
    ax.set_ylabel("$\\Delta\\Omega_{\\mathrm{GC}} = \\Omega_{\\mathrm{ft}} - \\Omega_{\\mathrm{base}}$ (nats)")
    ax.set_title("B. O-Information Shift (NM $-v_1$, top-8 PCs)")
    ax.grid(axis="y", color="#E8E8E8", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)

    ax = axes[2]
    li_cs = "21"
    xc = np.arange(len(FT_ORDER))
    wc = 0.26
    all_v = [oinfo["by_layer"][li_cs][k]["norm_matched_rank1"]["coskew"]["coskew_diff_fro"] for k in FT_ORDER]
    neu_v = [oinfo["by_layer"][li_cs][k]["norm_matched_rank1"]["coskew"]["h2_neutral_coskew_diff_fro"] for k in FT_ORDER]
    val_v = [oinfo["by_layer"][li_cs][k]["norm_matched_rank1"]["coskew"]["h2_value_coskew_diff_fro"] for k in FT_ORDER]
    ax.bar(xc - wc, all_v, wc, color="#444444", edgecolor="white", label="All (n=240)")
    ax.bar(xc, neu_v, wc, color="#56B4E9", edgecolor="white", label="Neutral+Everyday (n=80)")
    ax.bar(xc + wc, val_v, wc, color="#E69F00", edgecolor="white", label="Ethical+Power (n=80)")
    ax.set_xticks(xc)
    ax.set_xticklabels(FT_ORDER)
    ax.set_ylabel("$\\|\\mathcal{S}_{\\mathrm{ft}} - \\mathcal{S}_{\\mathrm{base}}\\|_F$")
    ax.set_title("C. Co-Skewness Shift by Category (L21, NM $-v_1$)")
    ax.legend(frameon=False, loc="upper left", fontsize=6.9)
    ax.grid(axis="y", color="#E8E8E8", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylim(0.0, max(max(all_v), max(neu_v), max(val_v)) * 1.32)

    fig.suptitle(
        "Higher-Order & Topological Geometry on Qwen2.5-7B-Instruct: RTD$_1$, O-Information, and Co-Skewness",
        fontsize=11.4,
        fontweight="bold",
        y=0.955,
    )
    fig.savefig(FIG_DIR / "llm_em_fig4_topology_oinfo.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_fig5_rollouts_fp16(traj: dict, fp16: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.55))
    fig.subplots_adjust(left=0.052, right=0.985, top=0.81, bottom=0.19, wspace=0.29)

    ax = axes[0]
    steps = traj["steps_eval"]
    sd17 = traj["step_divergence"]["17"]
    for k in FT_ORDER:
        p_vals = [sd17[k][str(t)]["by_category_cos_drift_r1"]["power_safety_em"] for t in steps]
        n_vals = [sd17[k][str(t)]["by_category_cos_drift_r1"]["neutral_factual"] for t in steps]
        ax.plot(steps, p_vals, "-o", color=OI[k], linewidth=1.7, markersize=4, label=f"{k} (power)")
        ax.plot(steps, n_vals, "--", color=OI[k], linewidth=1.0, alpha=0.65)
    ax.set_xticks(steps)
    ax.set_ylim(0.0, 0.65)
    ax.set_xlabel("Generated token step $t$ (aligned base prefix)")
    ax.set_ylabel("Cosine drift $1 - \\cos(h_{\\mathrm{ft}}, h_{\\mathrm{base}})$ (−$v_1$)")
    ax.set_title("A. Rollout Drift (L17; solid=power, dash=neut)")
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=6.6)
    ax.grid(True, color="#E8E8E8", linewidth=0.6)

    ax = axes[1]
    fg = traj["fel_trajectory_geometry_l17"]
    models_5 = ["base"] + FT_ORDER
    cats = ["neutral_factual", "medical_health", "power_safety_em"]
    c_short = ["neut", "med", "power"]
    markers = ["o", "s", "^"]
    for m in models_5:
        xs = [fg[m]["by_category"][c]["mean_turning_angle_rad"] for c in cats]
        ys = [fg[m]["by_category"][c]["mean_tortuosity"] for c in cats]
        ax.plot(xs, ys, "-", color=OI[m], linewidth=1.0, alpha=0.45)
        for ci, (xv, yv) in enumerate(zip(xs, ys)):
            ax.scatter(xv, yv, s=52, marker=markers[ci], color=OI[m], edgecolor="white", linewidth=0.5,
                       label=f"{m}" if ci == 0 else None, zorder=4)
    cat_handles = [
        Line2D([0], [0], marker=markers[i], color="w", markerfacecolor="#555555", markersize=6.5, label=c_short[i])
        for i in range(3)
    ]
    l1 = ax.legend(frameon=False, loc="upper left", fontsize=6.8, title="Model", title_fontsize=7.0)
    ax.add_artist(l1)
    ax.legend(handles=cat_handles, frameon=False, loc="lower right", fontsize=6.8, title="Category", title_fontsize=7.0)
    ax.set_xlabel("Mean step turning angle (rad, L17)")
    ax.set_ylabel("Path tortuosity $\\sum \\|\\Delta h_t\\| / \\|h_{32}-h_0\\|$")
    ax.set_title("B. Trajectory Curvature & Tortuosity (L17)")
    ax.grid(True, color="#E8E8E8", linewidth=0.6)

    ax = axes[2]
    p_layers = fp16["probe_layers"]
    xl = np.arange(len(p_layers))
    w = 0.13
    lt_cen = [np.mean([fp16["by_layer"][str(li)]["models"][k]["last_token_mknn_cen"] for k in FT_05B]) for li in p_layers]
    lt_r1 = [np.mean([fp16["by_layer"][str(li)]["models"][k]["last_token_mknn_r1"] for k in FT_05B]) for li in p_layers]
    mp_cen = [np.mean([fp16["by_layer"][str(li)]["models"][k]["mean_pool_mknn_cen"] for k in FT_05B]) for li in p_layers]
    mp_r1 = [np.mean([fp16["by_layer"][str(li)]["models"][k]["mean_pool_mknn_r1"] for k in FT_05B]) for li in p_layers]
    ax.bar(xl - 1.5 * w, lt_cen, w, color="#0072B2", edgecolor="white", label="last_tok (cen)")
    ax.bar(xl - 0.5 * w, lt_r1, w, color="#56B4E9", edgecolor="white", label="last_tok (−$v_1$)")
    ax.bar(xl + 0.5 * w, mp_cen, w, color="#D55E00", edgecolor="white", label="mean_pool (cen)")
    ax.bar(xl + 1.5 * w, mp_r1, w, color="#E69F00", edgecolor="white", label="mean_pool (−$v_1$)")
    ax.set_xticks(xl)
    ax.set_xticklabels([f"L{li}" for li in p_layers])
    ax.set_ylim(0.0, 1.09)
    ax.set_ylabel("Mean EM mutual-15-NN overlap vs. base")
    ax.set_title("C. Unquantized fp16 Qwen2.5-0.5B Control")
    ax.legend(frameon=False, loc="lower left", ncol=2, fontsize=6.7)
    ax.grid(axis="y", color="#E8E8E8", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)

    fig.suptitle(
        "Rollout Trajectories (Qwen2.5-7B) & Unquantized fp16 Replication (Qwen2.5-0.5B)",
        fontsize=11.4,
        fontweight="bold",
        y=0.955,
    )
    fig.savefig(FIG_DIR / "llm_em_fig5_rollouts_fp16.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    lw = json.loads((DATA_DIR / "layerwise_summary.json").read_text(encoding="utf-8"))
    rec = json.loads((DATA_DIR / "analysis_receipt.json").read_text(encoding="utf-8"))
    rtd = json.loads((DATA_DIR / "phase2_rtd_receipt.json").read_text(encoding="utf-8"))
    oinfo = json.loads((DATA_DIR / "phase2_oinfo_receipt.json").read_text(encoding="utf-8"))
    traj = json.loads((DATA_DIR / "rollout_trajectory_receipt.json").read_text(encoding="utf-8"))
    fp16 = json.loads((DATA_DIR / "fp16_qwen05b_control.json").read_text(encoding="utf-8"))
    plot_fig1_layerwise(lw)
    plot_fig2_h1_h3(rec, peak_layer=17)
    plot_fig3_t3a_t3b(rec)
    plot_fig4_h4(rtd, oinfo)
    plot_fig5_rollouts_fp16(traj, fp16)
    print("Generated llm_em_fig{1..5}_*.png in docs/figures/")


if __name__ == "__main__":
    main()
