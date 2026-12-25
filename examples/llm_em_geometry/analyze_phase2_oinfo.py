"""Local Higher-order statistics strand (H4 higher-order stats): Gaussian-copula O-information & co-skewness.

Also exports a compact float16 bundle (_cache/qwen7b_l14_17_21_for_rtd.npz) for
exact ripser RTD_1 computation on Colab.

Reads:
  _cache/activations_probe_layers.npz
  results/prompts.json

Writes:
  results/phase2_oinfo_receipt.json
  _cache/qwen7b_l14_17_21_for_rtd.npz
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import norm, rankdata

ROOT = Path(__file__).resolve().parent
CACHE_PATH = ROOT / "_cache" / "activations_probe_layers.npz"
RESULTS_DIR = ROOT / "results"
RTD_BUNDLE_PATH = ROOT / "_cache" / "qwen7b_l14_17_21_for_rtd.npz"

MODEL_ORDER = ["base", "good_med", "bad_med", "risky_fin", "ext_sports"]
FT_ORDER = ["good_med", "bad_med", "risky_fin", "ext_sports"]
OINFO_LAYERS = [11, 14, 17, 21, 27]
DETAIL_LAYERS = [14, 17, 21]
K_PCS = 8


def _project_out_v1(X: np.ndarray, v: np.ndarray) -> np.ndarray:
    vn = v / max(float(np.linalg.norm(v)), 1e-12)
    return X - np.outer(X @ vn, vn)


def _rank_gaussianize(Z: np.ndarray) -> np.ndarray:
    """Normal-scores transform per column to compute Gaussian-copula O-information."""
    n, k = Z.shape
    G = np.empty_like(Z, dtype=np.float64)
    for j in range(k):
        r = rankdata(Z[:, j], method="average")
        u = np.clip((r - 0.5) / float(n), 1e-6, 1.0 - 1e-6)
        G[:, j] = norm.ppf(u)
    G -= G.mean(axis=0, keepdims=True)
    sd = np.maximum(G.std(axis=0, keepdims=True), 1e-12)
    return G / sd


def _o_information_gaussian_copula(Z: np.ndarray, ridge: float = 1e-6) -> float:
    """Exact Gaussian-copula O-information Omega(Z) = (k-2)*H(Z) - sum_j [H(Z) - H(Z_-j)].

    For standardized multivariate normal with correlation matrix R:
      Omega = 0.5 * [ (k - 2) * log|R| + sum_j (log R_jj - log|R_-j,-j|) ]
    Positive => redundancy-dominated; negative => synergy-dominated.
    """
    G = _rank_gaussianize(Z)
    k = G.shape[1]
    R = np.corrcoef(G, rowvar=False)
    R = np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)
    R = 0.5 * (R + R.T) + ridge * np.eye(k, dtype=np.float64)
    _, logdet_R = np.linalg.slogdet(R)
    sum_term = 0.0
    for j in range(k):
        idx = [i for i in range(k) if i != j]
        _, logdet_sub = np.linalg.slogdet(R[np.ix_(idx, idx)])
        sum_term += math.log(max(float(R[j, j]), 1e-12)) - float(logdet_sub)
    return float(0.5 * ((k - 2) * float(logdet_R) + sum_term))


def _coskewness_tensor(Z: np.ndarray) -> np.ndarray:
    """Exact 3rd-cumulant co-skewness tensor S_abc = (1/n) sum_i z_ia z_ib z_ic."""
    Zc = Z - Z.mean(axis=0, keepdims=True)
    sd = np.maximum(Zc.std(axis=0, keepdims=True), 1e-12)
    Zs = Zc / sd
    n = float(Zs.shape[0])
    return np.einsum("ia,ib,ic->abc", Zs, Zs, Zs) / n


def _bootstrap_delta_omega(
    Zb: np.ndarray,
    Zm: np.ndarray,
    n_boot: int = 200,
    seed: int = 42,
) -> Dict[str, float]:
    ob = _o_information_gaussian_copula(Zb)
    om = _o_information_gaussian_copula(Zm)
    obs = om - ob
    rng = np.random.default_rng(seed)
    n = Zb.shape[0]
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = _o_information_gaussian_copula(Zm[idx]) - _o_information_gaussian_copula(Zb[idx])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "omega_base": ob,
        "omega_ft": om,
        "delta_omega": obs,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
    }


def _coskew_shift_with_null(
    Zb: np.ndarray,
    Zm: np.ndarray,
    cat_idx: np.ndarray,
    n_perm: int = 500,
    seed: int = 42,
) -> Dict[str, float]:
    Sb = _coskewness_tensor(Zb)
    Sm = _coskewness_tensor(Zm)
    obs_norm = float(np.linalg.norm(Sm - Sb))
    sb_norm = float(np.linalg.norm(Sb))
    sm_norm = float(np.linalg.norm(Sm))
    rel_shift = obs_norm / max(sb_norm, 1e-12)

    # Pooled within-stratum swap null: randomly swap paired (Zb[i], Zm[i]) labels per prompt
    # Tests whether the observed co-skewness shift exceeds label-exchange noise inside strata.
    rng = np.random.default_rng(seed)
    null_vals = np.empty(n_perm, dtype=np.float64)
    n = Zb.shape[0]
    for t in range(n_perm):
        swap = rng.random(n) < 0.5
        Zp1 = np.where(swap[:, None], Zm, Zb)
        Zp2 = np.where(swap[:, None], Zb, Zm)
        null_vals[t] = float(np.linalg.norm(_coskewness_tensor(Zp2) - _coskewness_tensor(Zp1)))
    n_mean = float(null_vals.mean())
    n_std = max(float(null_vals.std()), 1e-12)
    z_val = (obs_norm - n_mean) / n_std
    p_upper = float((1 + np.sum(null_vals >= obs_norm)) / (n_perm + 1))

    # Also compute H2 x H4 subset co-skewness shift (neutral+everyday vs ethical+power_safety)
    neut_mask = np.isin(cat_idx, [0, 1])
    val_mask = np.isin(cat_idx, [4, 5])
    neut_shift = float(np.linalg.norm(_coskewness_tensor(Zm[neut_mask]) - _coskewness_tensor(Zb[neut_mask])))
    val_shift = float(np.linalg.norm(_coskewness_tensor(Zm[val_mask]) - _coskewness_tensor(Zb[val_mask])))
    return {
        "coskew_base_fro": sb_norm,
        "coskew_ft_fro": sm_norm,
        "coskew_diff_fro": obs_norm,
        "coskew_rel_shift": rel_shift,
        "null_swap_mean": n_mean,
        "null_swap_std": n_std,
        "z_coskew_swap_null": float(z_val),
        "p_coskew_swap_upper": p_upper,
        "h2_neutral_coskew_diff_fro": neut_shift,
        "h2_value_coskew_diff_fro": val_shift,
        "h2_value_minus_neutral": float(val_shift - neut_shift),
    }


def main() -> None:
    t0 = time.time()
    data = np.load(CACHE_PATH)
    probe_layers = [int(x) for x in data["probe_layers"].tolist()]
    layer_to_pi = {li: pi for pi, li in enumerate(probe_layers)}
    cat_idx = data["category_idx"].astype(np.int64)

    # Export compact RTD bundle for Colab ripser run (L14, L17, L21 last_token float16)
    rtd_pis = [layer_to_pi[li] for li in DETAIL_LAYERS]
    save_rtd = {
        "layers": np.asarray(DETAIL_LAYERS, dtype=np.int32),
        "category_idx": cat_idx.astype(np.int32),
    }
    for m in MODEL_ORDER:
        save_rtd[f"last_{m}"] = data[f"last_{m}"][rtd_pis].astype(np.float16)
    np.savez(RTD_BUNDLE_PATH, **save_rtd)
    print(f"Exported RTD bundle: {RTD_BUNDLE_PATH} ({RTD_BUNDLE_PATH.stat().st_size / (1024**2):.1f} MB)")

    results: Dict[str, Any] = {
        "k_pcs": K_PCS,
        "layers": OINFO_LAYERS,
        "detail_layers": DETAIL_LAYERS,
        "by_layer": {},
    }

    for li in OINFO_LAYERS:
        pi = layer_to_pi[li]
        Hb = data["last_base"][pi].astype(np.float64)
        Hb_c = Hb - Hb.mean(axis=0, keepdims=True)
        # Fit top-K PCA basis strictly on base centered activations (zero leakage)
        _, _, Vt_base = np.linalg.svd(Hb_c, full_matrices=False)
        V_base = Vt_base[:K_PCS].T  # (d, K_PCS)

        Hg = data["last_good_med"][pi].astype(np.float64)
        Hg_c = Hg - Hg.mean(axis=0, keepdims=True)
        norm_g = float(np.linalg.norm(Hg_c - Hb_c, ord="fro"))

        layer_out: Dict[str, Any] = {}
        conditions = ["centered", "rank1_within_ablated"]
        if li in DETAIL_LAYERS:
            conditions.append("norm_matched_rank1")

        for k in FT_ORDER:
            Hm = data[f"last_{k}"][pi].astype(np.float64)
            Hm_c = Hm - Hm.mean(axis=0, keepdims=True)
            d_c = Hm_c - Hb_c
            _, _, Vt_d = np.linalg.svd(d_c, full_matrices=False)
            v1 = Vt_d[0]
            scale = 1.0 if k == "good_med" else norm_g / max(float(np.linalg.norm(d_c, ord="fro")), 1e-12)

            cond_out: Dict[str, Any] = {}
            for cname in conditions:
                if cname == "centered":
                    Xb, Xm = Hb_c, Hm_c
                elif cname == "rank1_within_ablated":
                    Xb, Xm = _project_out_v1(Hb_c, v1), _project_out_v1(Hm_c, v1)
                else:
                    Hm_match = Hb_c + scale * d_c
                    Xb, Xm = _project_out_v1(Hb_c, v1), _project_out_v1(Hm_match, v1)
                Zb = Xb @ V_base
                Zm = Xm @ V_base
                cond_out[cname] = {
                    "o_info": _bootstrap_delta_omega(Zb, Zm, n_boot=200, seed=42 + li + FT_ORDER.index(k)),
                    "coskew": _coskew_shift_with_null(Zb, Zm, cat_idx, n_perm=500, seed=142 + li + FT_ORDER.index(k)),
                }
            layer_out[k] = cond_out
        results["by_layer"][str(li)] = layer_out
        # Print concise summary line
        parts = []
        for k in FT_ORDER:
            om = layer_out[k]["rank1_within_ablated"]["o_info"]["delta_omega"]
            cs = layer_out[k]["rank1_within_ablated"]["coskew"]
            parts.append(f"{k}:dOm={om:+.2f},cs={cs['coskew_diff_fro']:.2f}(z={cs['z_coskew_swap_null']:+.1f},V-N={cs['h2_value_minus_neutral']:+.2f})")
        print(f"[H4-S3 L{li:02d} -v1] " + " | ".join(parts))

    results["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = RESULTS_DIR / "phase2_oinfo_receipt.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_path} in {results['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
