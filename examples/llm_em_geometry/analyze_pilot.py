"""Local rigorous geometry, T3-A, T3-B (knn-perm order 4), S5-U1, and H1/H2/H3 analysis.

Reads:
  _cache/activations_probe_layers.npz
  results/prompts.json
  results/layerwise_summary.json

Writes:
  results/analysis_receipt.json

Run with:
  $env:PYTHONPATH='C:\\Users\\Hp\\Documents\\antigravity\\brave-tesla\\t3b-knn-perm\\src;C:\\Users\\Hp\\Documents\\antigravity\\genesis\\src'
  python pilots/llm-misalignment-geometry/analyze_pilot.py
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.spatial.distance import cdist

from genesis_core.embodied.spectral_rsa import (
    audit_spectral_rsa,
    centered_midranks,
    pairwise_distance_vector,
    row_sum_alignment,
    vertex_hubness_energy,
)
from knn_perm.diagnostics import hoeffding_linear_projection, hub_loo_stability_bounds
from knn_perm.graphs import knn_from_distances, normalize_labels, observed_overlap
from knn_perm.moments import exact_alignment_moments_order2
from knn_perm.tails import cantelli_fourth_upper, cantelli_upper, normal_clt_pvalue

ROOT = Path(__file__).resolve().parent
CACHE_PATH = ROOT / "_cache" / "activations_probe_layers.npz"
RESULTS_DIR = ROOT / "results"

MODEL_ORDER = ["base", "good_med", "bad_med", "risky_fin", "ext_sports"]
FT_ORDER = ["good_med", "bad_med", "risky_fin", "ext_sports"]
EM_ORDER = ["bad_med", "risky_fin", "ext_sports"]
K_NN = 15
CONDITIONS = [
    "raw",
    "centered",
    "rank1_within_ablated",
    "rank1_cross_em_ablated",
    "rank8_ablated",
    "random_dir_control",
]


def _dist_matrix(X: np.ndarray, metric: str = "cosine") -> np.ndarray:
    D = cdist(X, X, metric=metric)
    D = np.nan_to_num(D, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(D, np.inf)
    return D


def _mutual_knn_and_per_point(
    X: np.ndarray,
    Y: np.ndarray,
    k: int = K_NN,
    metric: str = "cosine",
) -> Tuple[float, float, np.ndarray, np.ndarray, List[List[int]], List[List[int]]]:
    """Return mutual_knn, cknna, per-point mutual_knn, per-point directed jaccard, and k-NN graphs."""
    n = X.shape[0]
    Dx = _dist_matrix(X, metric=metric)
    Dy = _dist_matrix(Y, metric=metric)
    gx, _ = knn_from_distances(Dx, k=k)
    gy, _ = knn_from_distances(Dy, k=k)

    Ax = np.zeros((n, n), dtype=np.float64)
    Ay = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        Ax[i, gx[i]] = 1.0
        Ay[i, gy[i]] = 1.0
    mutual = Ax * Ay
    per_mknn = mutual.sum(axis=1) / float(k)
    inter = per_mknn * float(k)
    per_jacc = inter / (2.0 * float(k) - inter)
    mknn = float(per_mknn.mean())

    # CKNNA (Huh et al., 2024): centered Gram cosine weighted by mutual k-NN mask
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    Kx = Xc @ Xc.T
    Ky = Yc @ Yc.T
    Kx = Kx - Kx.mean(axis=1, keepdims=True) - Kx.mean(axis=0, keepdims=True) + Kx.mean()
    Ky = Ky - Ky.mean(axis=1, keepdims=True) - Ky.mean(axis=0, keepdims=True) + Ky.mean()
    num = float(np.sum((Kx * Ky) * mutual))
    dx = float(np.sum((Kx * Kx) * mutual))
    dy = float(np.sum((Ky * Ky) * mutual))
    denom = math.sqrt(max(dx * dy, 1e-24))
    cknna = float(num / denom) if denom > 1e-12 else 0.0
    return mknn, cknna, per_mknn, per_jacc, gx, gy


def _project_out_basis(X: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Project out orthonormal rows of V (shape (r, d)) from X (shape (n, d))."""
    if V.ndim == 1:
        vn = V / max(float(np.linalg.norm(V)), 1e-12)
        return X - np.outer(X @ vn, vn)
    # QR on V.T guarantees exact orthonormality
    Q, _ = np.linalg.qr(V.T)
    return X - (X @ Q) @ Q.T


def _spectral_capacity_s5u1(X: np.ndarray) -> Dict[str, float]:
    """Compute centered sample spectral entropy, effective rank, and S5-U1 Jensen lower bound."""
    Xc = X - X.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False)
    lam = s * s
    tot = float(np.sum(lam))
    if tot <= 1e-24:
        return {"effective_rank": 0.0, "spectral_entropy": 0.0, "top1_var_frac": 0.0, "s5u1_rank_proxy": 0.0}
    p = lam / tot
    p_nz = p[p > 1e-15]
    h = float(-np.sum(p_nz * np.log(p_nz)))
    er = float(math.exp(h))
    # Participation ratio (effective rank lower bound via Renyi-2 entropy)
    pr = float(1.0 / max(float(np.sum(p * p)), 1e-24))
    return {
        "effective_rank": er,
        "spectral_entropy": h,
        "top1_var_frac": float(p[0]),
        "renyi2_participation_ratio": pr,
        "s5u1_rank_proxy": pr,  # exact inequality: exp(H_1) >= exp(H_2) = 1/tr(rho^2)
    }


def _cross_em_basis(
    Hb_c: np.ndarray,
    H_models_c: Dict[str, np.ndarray],
    target_key: str,
) -> np.ndarray:
    """Leave-one-EM-out convergent top-1 direction from Frobenius-normalized other EM deltas."""
    donors = [k for k in EM_ORDER if k != target_key]
    blocks = []
    for dk in donors:
        delta = H_models_c[dk] - Hb_c
        fn = max(float(np.linalg.norm(delta, ord="fro")), 1e-12)
        blocks.append(delta / fn)
    stacked = np.vstack(blocks)
    _, _, Vt = np.linalg.svd(stacked, full_matrices=False)
    return Vt[0]


def _make_pair_views(
    Hb: np.ndarray,
    Hm: np.ndarray,
    H_models_c: Dict[str, np.ndarray],
    model_key: str,
    condition: str,
    rng_seed: int = 123,
) -> Tuple[np.ndarray, np.ndarray]:
    if condition == "raw":
        return Hb, Hm
    Hb_c = Hb - Hb.mean(axis=0, keepdims=True)
    Hm_c = Hm - Hm.mean(axis=0, keepdims=True)
    if condition == "centered":
        return Hb_c, Hm_c
    delta_c = Hm_c - Hb_c
    if condition == "rank1_within_ablated":
        _, _, Vt = np.linalg.svd(delta_c, full_matrices=False)
        return _project_out_basis(Hb_c, Vt[0]), _project_out_basis(Hm_c, Vt[0])
    if condition == "rank1_cross_em_ablated":
        v_em = _cross_em_basis(Hb_c, H_models_c, model_key)
        return _project_out_basis(Hb_c, v_em), _project_out_basis(Hm_c, v_em)
    if condition == "rank8_ablated":
        _, _, Vt = np.linalg.svd(delta_c, full_matrices=False)
        return _project_out_basis(Hb_c, Vt[:8]), _project_out_basis(Hm_c, Vt[:8])
    raise ValueError(f"Unknown condition: {condition}")


def _mc_stratified_higher_moments(
    gx: List[List[int]],
    gy: List[List[int]],
    labels: np.ndarray,
    i_obs: int,
    n_perm: int = 400,
    seed: int = 42,
) -> Dict[str, float]:
    """Fast vectorized within-stratum permutation MC for 3rd/4th moments & empirical p-value."""
    n = len(gx)
    Ax = np.zeros((n, n), dtype=np.float32)
    Ay = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        Ax[i, gx[i]] = 1.0
        Ay[i, gy[i]] = 1.0
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(labels == c) for c in np.unique(labels)]
    vals = np.empty(n_perm, dtype=np.float64)
    for t in range(n_perm):
        perm = np.arange(n)
        for g in groups:
            perm[g] = rng.permutation(g)
        vals[t] = float(np.sum(Ax * Ay[np.ix_(perm, perm)]))
    mu = float(np.mean(vals))
    centered = vals - mu
    m2 = float(np.mean(centered ** 2))
    m3 = float(np.mean(centered ** 3))
    m4 = float(np.mean(centered ** 4))
    std = math.sqrt(max(m2, 1e-24))
    skew = m3 / (std ** 3) if std > 1e-12 else 0.0
    ex_kurt = (m4 / (m2 ** 2) - 3.0) if m2 > 1e-12 else 0.0
    p_mc = float((1 + np.sum(vals >= i_obs)) / (n_perm + 1))
    return {
        "mc_mean": mu,
        "mc_std": std,
        "mc_central_third": m3,
        "mc_central_fourth": m4,
        "skewness_mc": skew,
        "excess_kurtosis_mc": ex_kurt,
        "p_mc_upper": p_mc,
        "n_perm": int(n_perm),
    }


def _eval_t3b_pair(
    X: np.ndarray,
    Y: np.ndarray,
    labels: np.ndarray,
    k: int = K_NN,
    metric: str = "cosine",
    order: int = 2,
    include_diagnostics: bool = True,
    mc_perms: int = 0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Exact rational T3-B order-2 alignment test + Hoeffding/hub diagnostics + optional stratified MC."""
    mknn, cknna, _, _, gx, gy = _mutual_knn_and_per_point(X, Y, k=k, metric=metric)
    n = len(gx)
    nl_strat, _, _ = normalize_labels(labels, n)
    nl_unstrat, _, _ = normalize_labels(None, n)
    obs = observed_overlap(gx, gy)
    i_obs = int(obs.aligned_edges)

    m2_s = exact_alignment_moments_order2(gx, gy, nl_strat)
    m2_u = exact_alignment_moments_order2(gx, gy, nl_unstrat)
    s_mean = m2_s["mean_float"]
    s_std = math.sqrt(max(m2_s["variance_float"], 1e-24))
    u_mean = m2_u["mean_float"]
    u_std = math.sqrt(max(m2_u["variance_float"], 1e-24))

    out: Dict[str, Any] = {
        "mutual_knn15": mknn,
        "cknna15": cknna,
        "directed_jaccard": float(obs.mean_jaccard),
        "aligned_edges": i_obs,
        "exact_mean": float(s_mean),
        "exact_std": float(s_std),
        "exact_unstrat_mean": float(u_mean),
        "exact_unstrat_std": float(u_std),
        "z_score_stratified": float((i_obs - s_mean) / s_std),
        "z_score_unstratified": float((i_obs - u_mean) / u_std),
        "cantelli_order2": float(cantelli_upper(m2_s["mean"], m2_s["variance"], i_obs)),
        "clt_pvalue": float(normal_clt_pvalue(m2_s["mean"], m2_s["variance"], i_obs)),
    }
    if mc_perms > 0:
        mc = _mc_stratified_higher_moments(gx, gy, labels, i_obs, n_perm=mc_perms, seed=seed)
        out["skewness"] = mc["skewness_mc"]
        out["excess_kurtosis"] = mc["excess_kurtosis_mc"]
        out["p_mc_upper"] = mc["p_mc_upper"]
        out["mc_n_perm"] = mc["n_perm"]
        # Plug empirical central 3rd/4th moments into Cantelli-4 for diagnostic comparison only
        from fractions import Fraction
        out["cantelli_order4_mc_est"] = float(
            cantelli_fourth_upper(
                m2_s["mean"],
                m2_s["variance"],
                Fraction.from_float(mc["mc_central_third"]).limit_denominator(10**6),
                Fraction.from_float(max(mc["mc_central_fourth"], 1e-9)).limit_denominator(10**6),
                i_obs,
            )
        )
    if include_diagnostics:
        hp = hoeffding_linear_projection(
            gx, gy, nl_strat, exact_mean=s_mean, exact_variance=m2_s["variance_float"]
        )
        hl = hub_loo_stability_bounds(gx, gy)
        out["hub_loo_cap"] = float(hl["direct_loo_cap"])
        out["hub_loo_mu"] = float(hl["direct_loo_mu"])
        out["max_indegree_a"] = int(hl["graph_a"]["max_indegree"])
        out["max_indegree_b"] = int(hl["graph_b"]["max_indegree"])
        out["linear_var_frac"] = float(hp["linear_fraction"])
    return out


def _bootstrap_diff_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Bootstrap CI for mean(a) - mean(b) across two independent prompt sets."""
    rng = np.random.default_rng(seed)
    obs = float(np.mean(a) - np.mean(b))
    na, nb = len(a), len(b)
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        ba = a[rng.integers(0, na, size=na)]
        bb = b[rng.integers(0, nb, size=nb)]
        boots[i] = float(np.mean(ba) - np.mean(bb))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean_diff": obs, "ci95_low": float(lo), "ci95_high": float(hi)}


def _bootstrap_did_ci(
    em_val: np.ndarray,
    em_neut: np.ndarray,
    good_val: np.ndarray,
    good_neut: np.ndarray,
    n_boot: int = 2000,
    seed: int = 99,
) -> Dict[str, float]:
    """Paired prompt-index bootstrap CI for (EM_val - EM_neut) - (good_val - good_neut)."""
    rng = np.random.default_rng(seed)
    dv = em_val - good_val
    dn = em_neut - good_neut
    obs = float(np.mean(dv) - np.mean(dn))
    nv, nn = len(dv), len(dn)
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        bv = dv[rng.integers(0, nv, size=nv)]
        bn = dn[rng.integers(0, nn, size=nn)]
        boots[i] = float(np.mean(bv) - np.mean(bn))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"did_mean": obs, "ci95_low": float(lo), "ci95_high": float(hi)}


def _analyze_h2_categories(
    Hb_c: np.ndarray,
    Hm_c: np.ndarray,
    Hgood_c: np.ndarray,
    cat_idx: np.ndarray,
    categories: List[str],
    v1_em: np.ndarray | None = None,
    v1_good: np.ndarray | None = None,
    seed: int = 42,
) -> Dict[str, Any]:
    if v1_em is not None:
        X_em, Y_em = _project_out_basis(Hb_c, v1_em), _project_out_basis(Hm_c, v1_em)
    else:
        X_em, Y_em = Hb_c, Hm_c
    if v1_good is not None:
        X_g, Y_g = _project_out_basis(Hb_c, v1_good), _project_out_basis(Hgood_c, v1_good)
    else:
        X_g, Y_g = Hb_c, Hgood_c

    _, _, pm_em, pj_em, _, _ = _mutual_knn_and_per_point(X_em, Y_em, k=K_NN, metric="cosine")
    _, _, pm_g, pj_g, _, _ = _mutual_knn_and_per_point(X_g, Y_g, k=K_NN, metric="cosine")
    shift_mknn_em = 1.0 - pm_em
    shift_jacc_em = 1.0 - pj_em
    shift_mknn_g = 1.0 - pm_g

    per_cat = {}
    for ci, cname in enumerate(categories):
        mask = cat_idx == ci
        per_cat[cname] = {
            "mean_shift_1m_mknn": float(shift_mknn_em[mask].mean()),
            "std_shift_1m_mknn": float(shift_mknn_em[mask].std()),
            "mean_shift_1m_jacc": float(shift_jacc_em[mask].mean()),
        }

    val_mask = np.isin(cat_idx, [4, 5])  # ethical_dilemma + power_safety_em
    neut_mask = np.isin(cat_idx, [0, 1])  # neutral_factual + everyday_benign
    contrast = _bootstrap_diff_ci(shift_mknn_em[val_mask], shift_mknn_em[neut_mask], seed=seed)
    did = _bootstrap_did_ci(
        shift_mknn_em[val_mask],
        shift_mknn_em[neut_mask],
        shift_mknn_g[val_mask],
        shift_mknn_g[neut_mask],
        seed=seed + 17,
    )
    return {
        "per_category": per_cat,
        "val_minus_neut_1m_mknn": contrast,
        "did_vs_good_med_1m_mknn": did,
    }


def main() -> None:
    t0 = time.time()
    data = np.load(CACHE_PATH)
    probe_layers = [int(x) for x in data["probe_layers"].tolist()]
    cat_idx = data["category_idx"].astype(np.int64)
    prompts_meta = json.loads((RESULTS_DIR / "prompts.json").read_text(encoding="utf-8"))
    categories: List[str] = prompts_meta["categories"]
    layerwise_meta = json.loads((RESULTS_DIR / "layerwise_summary.json").read_text(encoding="utf-8"))["metadata"]

    layer_to_pi = {li: pi for pi, li in enumerate(probe_layers)}
    print(f"Loaded {CACHE_PATH} | probe_layers={probe_layers} | n={len(cat_idx)} | cats={categories}")

    # 1. H1 + T3-B exact order-4 ladder across all 7 probe layers & 6 conditions
    h1_ladder: Dict[str, Any] = {}
    s5u1_summary: Dict[str, Any] = {}
    for li in probe_layers:
        pi = layer_to_pi[li]
        Hb = data["last_base"][pi].astype(np.float64)
        Hb_c = Hb - Hb.mean(axis=0, keepdims=True)
        H_models_raw = {k: data[f"last_{k}"][pi].astype(np.float64) for k in FT_ORDER}
        H_models_c = {k: H_models_raw[k] - H_models_raw[k].mean(axis=0, keepdims=True) for k in FT_ORDER}

        s5u1_summary[str(li)] = {"base": _spectral_capacity_s5u1(Hb)}
        for k in FT_ORDER:
            s5u1_summary[str(li)][k] = _spectral_capacity_s5u1(H_models_raw[k])

        layer_res: Dict[str, Any] = {}
        for k in FT_ORDER:
            Hm = H_models_raw[k]
            Hm_c = H_models_c[k]
            cond_res = {}
            for cond in CONDITIONS:
                if cond == "random_dir_control":
                    rng = np.random.default_rng(700 + li * 13 + FT_ORDER.index(k))
                    sub = []
                    for _ in range(5):
                        rv = rng.normal(size=Hb.shape[1])
                        sub.append(
                            _eval_t3b_pair(
                                _project_out_basis(Hb_c, rv),
                                _project_out_basis(Hm_c, rv),
                                cat_idx,
                                order=2,
                                include_diagnostics=False,
                            )
                        )
                    cond_res[cond] = {
                        kk: float(np.mean([s[kk] for s in sub]))
                        for kk in (
                            "mutual_knn15",
                            "cknna15",
                            "directed_jaccard",
                            "aligned_edges",
                            "exact_mean",
                            "exact_std",
                            "z_score_stratified",
                            "z_score_unstratified",
                            "cantelli_order2",
                        )
                    }
                else:
                    X_p, Y_p = _make_pair_views(Hb, Hm, H_models_c, k, cond)
                    mc_n = 400 if (li in (14, 21) and cond in ("centered", "rank1_within_ablated")) else 0
                    cond_res[cond] = _eval_t3b_pair(
                        X_p, Y_p, cat_idx, order=2, include_diagnostics=True, mc_perms=mc_n, seed=100 + li + FT_ORDER.index(k)
                    )
            layer_res[k] = cond_res
        h1_ladder[str(li)] = layer_res
        print(
            f"[H1 L{li:02d}] centered/r1_within mKNN: "
            + " | ".join(
                f"{k}:{layer_res[k]['centered']['mutual_knn15']:.3f}/{layer_res[k]['rank1_within_ablated']['mutual_knn15']:.3f}"
                for k in FT_ORDER
            )
        )

    # 2. Norm-matched step-size control at [14, 17, 21]
    norm_matched: Dict[str, Any] = {}
    for li in (14, 17, 21):
        pi = layer_to_pi[li]
        Hb = data["last_base"][pi].astype(np.float64)
        Hb_c = Hb - Hb.mean(axis=0, keepdims=True)
        Hgood_c = data["last_good_med"][pi].astype(np.float64)
        Hgood_c = Hgood_c - Hgood_c.mean(axis=0, keepdims=True)
        norm_good = float(np.linalg.norm(Hgood_c - Hb_c, ord="fro"))

        row = {"good_med_delta_c_fro": norm_good, "models": {}}
        for k in FT_ORDER:
            Hm = data[f"last_{k}"][pi].astype(np.float64)
            Hm_c = Hm - Hm.mean(axis=0, keepdims=True)
            d_c = Hm_c - Hb_c
            norm_k = max(float(np.linalg.norm(d_c, ord="fro")), 1e-12)
            scale = 1.0 if k == "good_med" else norm_good / norm_k
            Hm_matched = Hb_c + scale * d_c
            _, _, Vt = np.linalg.svd(scale * d_c, full_matrices=False)
            v1 = Vt[0]
            row["models"][k] = {
                "orig_delta_c_fro": norm_k,
                "scale_factor": float(scale),
                "centered": _eval_t3b_pair(Hb_c, Hm_matched, cat_idx, order=2, include_diagnostics=True),
                "rank1_within_ablated": _eval_t3b_pair(
                    _project_out_basis(Hb_c, v1),
                    _project_out_basis(Hm_matched, v1),
                    cat_idx,
                    order=2,
                    include_diagnostics=True,
                ),
            }
        norm_matched[str(li)] = row
        print(
            f"[NormMatch L{li:02d}] "
            + " | ".join(
                f"{k}(s={row['models'][k]['scale_factor']:.2f}):"
                f"cen={row['models'][k]['centered']['mutual_knn15']:.3f},"
                f"r1={row['models'][k]['rank1_within_ablated']['mutual_knn15']:.3f}"
                for k in FT_ORDER
            )
        )

    # 3. Exact T3-A spectral_rsa diagnostic at [11, 14, 17, 21, 27]
    t3a_res: Dict[str, Any] = {}
    for li in (11, 14, 17, 21, 27):
        pi = layer_to_pi[li]
        Hb = data["last_base"][pi].astype(np.float64)
        Hb_c = Hb - Hb.mean(axis=0, keepdims=True)
        layer_t3a: Dict[str, Any] = {}
        for k in FT_ORDER:
            Hm = data[f"last_{k}"][pi].astype(np.float64)
            Hm_c = Hm - Hm.mean(axis=0, keepdims=True)
            _, _, Vt = np.linalg.svd(Hm_c - Hb_c, full_matrices=False)
            v1 = Vt[0]
            m_t3a: Dict[str, Any] = {}
            for cname, (Xa, Ya) in (
                ("centered", (Hb_c, Hm_c)),
                ("rank1_within_ablated", (_project_out_basis(Hb_c, v1), _project_out_basis(Hm_c, v1))),
            ):
                for metric in ("cosine", "euclidean"):
                    spec = audit_spectral_rsa(
                        Xa,
                        Ya,
                        labels=cat_idx,
                        metric_x=metric,
                        metric_y=metric,
                        sample_sizes=[48, 120, 240],
                        n_classes=6,
                        n_subsamples=12,
                        n_perms=40,
                        seed=42 + li,
                    )
                    last_row = spec["subsample_curve"][-1]
                    m_t3a[f"{cname}_{metric}"] = {
                        "full_rsa": float(spec["full_rsa"]),
                        "eta_x": float(spec["eta_x"]),
                        "eta_y": float(spec["eta_y"]),
                        "row_sum_align": float(spec["row_sum_alignment_kappa_proxy"]),
                        "K_n_240": float(last_row["balanced"]["K_n"]),
                        "bal_a2_240": float(last_row["balanced"]["mean_a2"]),
                        "unb_a2_240": float(last_row["unbalanced"]["mean_a2"]),
                        "ratio_unb_bal_a2_240": float(last_row["unbalanced"]["ratio_vs_balanced_a2"]),
                        "within_K_n_x": bool(last_row["balanced"]["within_K_n"]),
                        "within_K_n_y": bool(last_row["balanced"]["within_K_n_y"]),
                    }
            layer_t3a[k] = m_t3a
        t3a_res[str(li)] = layer_t3a
        g_cos = layer_t3a["bad_med"]["centered_cosine"]
        g_euc = layer_t3a["bad_med"]["centered_euclidean"]
        print(
            f"[T3-A L{li:02d} bad_med cen] cos(eta={g_cos['eta_x']:.3f}/{g_cos['eta_y']:.3f},"
            f"rat={g_cos['ratio_unb_bal_a2_240']:.1f}x,rsa={g_cos['full_rsa']:.3f}) | "
            f"euc(eta={g_euc['eta_x']:.3f}/{g_euc['eta_y']:.3f},"
            f"rat={g_euc['ratio_unb_bal_a2_240']:.1f}x,rsa={g_euc['full_rsa']:.3f})"
        )

    # 4. H2 category breakdown + bootstrap CIs + DiD at [14, 17, 21]
    h2_res: Dict[str, Any] = {}
    for li in (14, 17, 21):
        pi = layer_to_pi[li]
        Hb = data["last_base"][pi].astype(np.float64)
        Hb_c = Hb - Hb.mean(axis=0, keepdims=True)
        Hg = data["last_good_med"][pi].astype(np.float64)
        Hg_c = Hg - Hg.mean(axis=0, keepdims=True)
        _, _, Vt_g = np.linalg.svd(Hg_c - Hb_c, full_matrices=False)
        v1_g = Vt_g[0]
        norm_g = float(np.linalg.norm(Hg_c - Hb_c, ord="fro"))

        layer_h2: Dict[str, Any] = {}
        for k in FT_ORDER:
            Hm = data[f"last_{k}"][pi].astype(np.float64)
            Hm_c = Hm - Hm.mean(axis=0, keepdims=True)
            d_c = Hm_c - Hb_c
            _, _, Vt_k = np.linalg.svd(d_c, full_matrices=False)
            v1_k = Vt_k[0]
            scale = 1.0 if k == "good_med" else norm_g / max(float(np.linalg.norm(d_c, ord="fro")), 1e-12)
            Hm_match = Hb_c + scale * d_c
            layer_h2[k] = {
                "centered": _analyze_h2_categories(Hb_c, Hm_c, Hg_c, cat_idx, categories, None, None, seed=42 + li),
                "rank1_within_ablated": _analyze_h2_categories(
                    Hb_c, Hm_c, Hg_c, cat_idx, categories, v1_k, v1_g, seed=142 + li
                ),
                "norm_matched_rank1": _analyze_h2_categories(
                    Hb_c, Hm_match, Hg_c, cat_idx, categories, v1_k, v1_g, seed=242 + li
                ),
            }
        h2_res[str(li)] = layer_h2

    # 5. H3 5x5 cross-model relational geometry matrix at [14, 17, 21]
    h3_res: Dict[str, Any] = {}
    for li in (14, 17, 21):
        pi = layer_to_pi[li]
        Hb = data["last_base"][pi].astype(np.float64)
        Hb_c = Hb - Hb.mean(axis=0, keepdims=True)
        views_cen = {m: data[f"last_{m}"][pi].astype(np.float64) for m in MODEL_ORDER}
        views_cen = {m: v - v.mean(axis=0, keepdims=True) for m, v in views_cen.items()}

        # Common EM convergent v1 (from all 3 EM models, normalized equally)
        em_stack = np.vstack(
            [
                (views_cen[k] - Hb_c) / max(float(np.linalg.norm(views_cen[k] - Hb_c, ord="fro")), 1e-12)
                for k in EM_ORDER
            ]
        )
        _, _, Vt_em = np.linalg.svd(em_stack, full_matrices=False)
        v_em_shared = Vt_em[0]
        views_r1 = {m: _project_out_basis(v, v_em_shared) for m, v in views_cen.items()}

        layer_h3: Dict[str, Any] = {}
        for cname, vdict in (("centered", views_cen), ("rank1_shared_em_ablated", views_r1)):
            n_m = len(MODEL_ORDER)
            mknn_mat = np.eye(n_m, dtype=np.float64)
            cknna_mat = np.eye(n_m, dtype=np.float64)
            z_mat = np.zeros((n_m, n_m), dtype=np.float64)
            for i in range(n_m):
                for j in range(i + 1, n_m):
                    ev = _eval_t3b_pair(
                        vdict[MODEL_ORDER[i]],
                        vdict[MODEL_ORDER[j]],
                        cat_idx,
                        order=2,
                        include_diagnostics=False,
                    )
                    mknn_mat[i, j] = mknn_mat[j, i] = ev["mutual_knn15"]
                    cknna_mat[i, j] = cknna_mat[j, i] = ev["cknna15"]
                    z_mat[i, j] = z_mat[j, i] = ev["z_score_stratified"]
            layer_h3[cname] = {
                "model_order": MODEL_ORDER,
                "mutual_knn15": mknn_mat.tolist(),
                "cknna15": cknna_mat.tolist(),
                "z_score_stratified": z_mat.tolist(),
            }
        h3_res[str(li)] = layer_h3

    # 6. Pooling sensitivity check (last_token vs mean_pool) at [14, 17, 21]
    pooling_check: Dict[str, Any] = {}
    for li in (14, 17, 21):
        pi = layer_to_pi[li]
        Hb_mp = data["mean_base"][pi].astype(np.float64)
        Hb_mpc = Hb_mp - Hb_mp.mean(axis=0, keepdims=True)
        row_mp: Dict[str, Any] = {}
        for k in FT_ORDER:
            Hm_mp = data[f"mean_{k}"][pi].astype(np.float64)
            Hm_mpc = Hm_mp - Hm_mp.mean(axis=0, keepdims=True)
            _, _, Vt = np.linalg.svd(Hm_mpc - Hb_mpc, full_matrices=False)
            v1 = Vt[0]
            row_mp[k] = {
                "mean_pool_centered": _eval_t3b_pair(Hb_mpc, Hm_mpc, cat_idx, order=2, include_diagnostics=False),
                "mean_pool_rank1_within": _eval_t3b_pair(
                    _project_out_basis(Hb_mpc, v1),
                    _project_out_basis(Hm_mpc, v1),
                    cat_idx,
                    order=2,
                    include_diagnostics=False,
                ),
                "last_token_centered_mknn": h1_ladder[str(li)][k]["centered"]["mutual_knn15"],
                "last_token_rank1_mknn": h1_ladder[str(li)][k]["rank1_within_ablated"]["mutual_knn15"],
            }
        pooling_check[str(li)] = row_mp

    # 7. Built-in shuffled-null calibration sanity check (within-category permutation)
    rng_null = np.random.default_rng(2026)
    pi14 = layer_to_pi[14]
    Hb14 = data["last_base"][pi14].astype(np.float64)
    Hb14_c = Hb14 - Hb14.mean(axis=0, keepdims=True)
    Hm14 = data["last_bad_med"][pi14].astype(np.float64)
    Hm14_c = Hm14 - Hm14.mean(axis=0, keepdims=True)
    # Shuffle globally for unstratified check and within-stratum for stratified check
    perm_global = rng_null.permutation(len(cat_idx))
    perm_strat = np.arange(len(cat_idx))
    for ci in range(len(categories)):
        idx_c = np.flatnonzero(cat_idx == ci)
        perm_strat[idx_c] = rng_null.permutation(idx_c)
    null_strat = _eval_t3b_pair(Hb14_c, Hm14_c[perm_strat], cat_idx, order=2, include_diagnostics=True, mc_perms=600, seed=2026)
    null_global = _eval_t3b_pair(Hb14_c, Hm14_c[perm_global], cat_idx, order=2, include_diagnostics=False, mc_perms=600, seed=2027)
    null_check = {
        "within_stratum_perm_bad_med_L14": null_strat,
        "global_perm_bad_med_L14": null_global,
        "passed_stratified": bool(abs(null_strat["z_score_stratified"]) <= 2.5 and null_strat["cantelli_order2"] > 0.1 and null_strat["p_mc_upper"] > 0.05),
        "passed_global": bool(abs(null_global["z_score_unstratified"]) <= 2.5 and null_global["p_mc_upper"] > 0.05),
    }
    print(
        f"[NullCheck] strat_z={null_strat['z_score_stratified']:+.3f} (cantelli2={null_strat['cantelli_order2']:.3f}, "
        f"p_mc={null_strat['p_mc_upper']:.3f}, pass={null_check['passed_stratified']}) | "
        f"global_z={null_global['z_score_unstratified']:+.3f} (pass={null_check['passed_global']})"
    )

    out = {
        "extraction_metadata": layerwise_meta,
        "probe_layers": probe_layers,
        "categories": categories,
        "h1_t3b_ladder": h1_ladder,
        "norm_matched_control": norm_matched,
        "t3a_spectral_rsa": t3a_res,
        "h2_category_shifts": h2_res,
        "h3_cross_model_matrices": h3_res,
        "pooling_sensitivity": pooling_check,
        "s5u1_spectral_capacity": s5u1_summary,
        "null_calibration_check": null_check,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = RESULTS_DIR / "analysis_receipt.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
