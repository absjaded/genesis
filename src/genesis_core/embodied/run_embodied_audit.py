"""Run the full Embodied NeuroAI audit (Experiments 1, 2a, 2b, controls, ablation, and 3)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from ..joint_probe.audit_pair import (
    _rename_model_for_pair,
    audit_pair,
    check_capacity_contract,
    verify_no_target_leakage,
)
from ..joint_probe.audit_triad import audit_triad
from ..joint_probe.constructors import (
    ALPHAS,
    AdaptiveTensionConstructor,
    TensionSubstrateConstructor,
    _apply_pca_proj,
    _apply_scaler,
    _apply_spectral_block,
    _fit_pca_proj,
    _fit_rcca,
    _fit_scaler_and_scale,
    _fit_spectral_block,
    _pairwise_sqdist,
    build_constructor_suite,
)
from ..joint_probe.metrics import (
    aucc,
    effective_rank,
    evaluate_regression_readout,
    fit_fast_ridge_loocv,
    predict_fast_ridge,
)
from .area2_bump import DEFAULT_CACHE_PATH, load_area2_bump
from .arm2link import inverse_dynamics_2link_features, simulate_bumped_arm_dataset
from .sensorimotor_model import make_oof_rnn_provider
from ..spectral_rsa import (
    audit_spectral_rsa,
    centered_midranks,
    pairwise_distance_vector,
    row_sum_alignment,
    vertex_hubness_energy,
)

DEFAULT_RECEIPT_PATH = Path.home() / ".cache" / "genesis_embodied" / "embodied_audit_receipt.json"


def _flatten_window(arr: np.ndarray, t_start: int, t_end: int) -> np.ndarray:
    """Flatten (n_trials, n_bins, n_feat) window [t_start:t_end] to (n_trials, (t_end-t_start)*n_feat)."""
    return arr[:, t_start:t_end, :].reshape(arr.shape[0], -1)


def _standardize_view(X: np.ndarray) -> np.ndarray:
    return StandardScaler().fit_transform(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0))


def _print_audit_summary(title: str, receipt: Dict[str, Any]) -> None:
    print(f"\n=== {title} ===")
    print(f"  verdict: {receipt['checks']['summary_verdict']}")
    print(
        f"  canary shuffled R^2: {receipt['checks']['leakage_canary']['shuffled_target_r2']:.4f} "
        f"(pass={receipt['checks']['leakage_canary']['passed']})"
    )
    geo = receipt["raw_pair_geometry"]
    print(
        f"  raw geometry: CKA={geo['linear_cka']:.3f} | RDM={geo['rdm_spearman']:.3f} | "
        f"kNN15={geo['knn15_jaccard']:.3f} | res(A|B)={geo['residual_energy_frac_A_given_B']:.3f} | "
        f"res(B|A)={geo['residual_energy_frac_B_given_A']:.3f}"
    )
    print(f"  {'Model':<32} {'AUCC':>8} {'Std':>7} {'EffRank':>8}")
    for name, m in receipt["models"].items():
        print(
            f"  {name:<32} {m['aucc_r2_mean']:>8.4f} {m['aucc_r2_std']:>7.4f} "
            f"{m['effective_rank_at_max_c']:>8.2f}"
        )


def _print_ood_summary(title: str, res: Dict[str, Any]) -> None:
    print(f"\n=== {title} ===")
    print(
        f"  folds={res['n_folds']} (leave-2-directions-out) | "
        f"canary shuffled R^2={res['leakage_canary']['shuffled_target_r2']:.4f} "
        f"(pass={res['leakage_canary']['passed']})"
    )
    print(f"  {'Model':<32} {'OOD AUCC':>8} {'Std':>7} {'EffRank':>8}")
    for name, m in res["models"].items():
        print(
            f"  {name:<32} {m['aucc_r2_mean']:>8.4f} {m['aucc_r2_std']:>7.4f} "
            f"{m['effective_rank_at_max_c']:>8.2f}"
        )


def _print_ablation_summary(title: str, res: Dict[str, Any]) -> None:
    print(f"\n=== {title} ===")
    for ck, cv in res["canaries"].items():
        print(f"  canary[{ck}] shuffled R^2={cv['shuffled_target_r2']:.4f} (pass={cv['passed']})")
    print(f"  {'Variant':<24} {'AUCC':>8} {'Std':>7} {'R2@32':>8}")
    for name, m in res["variants"].items():
        print(
            f"  {name:<24} {m['aucc_r2_mean']:>8.4f} {m['aucc_r2_std']:>7.4f} "
            f"{m['r2_curve'][-1]:>8.4f}"
        )


def _print_spectral_summary(title: str, spec: Dict[str, Any], euc_check: Dict[str, Any]) -> None:
    print(f"\n=== {title} ===")
    print(
        f"  n_total={spec['n_total']} | full_RSA={spec['full_rsa']:.4f} | "
        f"eta_x(cos)={spec['eta_x']:.4f} | eta_y(euc)={spec['eta_y']:.4f} | "
        f"row_sum_align(kappa_g)={spec['row_sum_alignment_kappa_proxy']:+.4f} | "
        f"delta_x={spec['delta_x']:.2e} | delta_y={spec['delta_y']:.2e}"
    )
    print(
        f"  Area2 Euclidean check: full_RSA={euc_check['full_rsa_euclidean']:.4f} | "
        f"eta_x(euc)={euc_check['eta_x_euclidean']:.4f} | "
        f"row_sum_align(euc)={euc_check['row_sum_alignment_euclidean']:+.4f}"
    )
    if spec["real_label_partition"] is not None:
        rp = spec["real_label_partition"]
        print(
            f"  real label counts={rp['counts']} | v1-v2={rp['v1_minus_v2']:+.5f} | "
            f"K(n)={rp['K_n']:.2e}"
        )
    print(
        f"  {'n':>4} {'RSA':>6} {'etaX':>6} {'a2_bal':>9} {'a2_unb':>9} {'ratX':>6} "
        f"{'etaY':>6} {'b2_bal':>9} {'b2_unb':>9} {'ratY':>6} {'K(n)':>9} {'okXY':>6}"
    )
    for row in spec["subsample_curve"]:
        b = row["balanced"]
        u = row["unbalanced"]
        ok_xy = f"{'T' if b['within_K_n'] else 'F'}/{'T' if b['within_K_n_y'] else 'F'}"
        print(
            f"  {row['n']:>4d} {row['mean_rsa']:>6.3f} {row['mean_eta_x']:>6.3f} "
            f"{b['mean_a2']:>9.2e} {u['mean_a2']:>9.2e} {u['ratio_vs_balanced_a2']:>5.1f}x "
            f"{row['mean_eta_y']:>6.3f} {b['mean_b2']:>9.2e} {u['mean_b2']:>9.2e} "
            f"{u['ratio_vs_balanced_b2']:>5.1f}x {b['K_n']:>9.2e} {ok_xy:>6}"
        )


def _run_leave_2_directions_out_ood(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    Y: np.ndarray,
    directions: np.ndarray,
    capacities: Sequence[int],
    seed: int = 42,
    name_a: str = "Area2",
    name_b: str = "Proprio2Link",
    name_c: str = "Kinematic",
) -> Dict[str, Any]:
    """Evaluate all constructors on 4 disjoint leave-2-directions-out OOD folds."""
    fold_groups = [(0, 1), (2, 3), (4, 5), (6, 7)]
    is_binary_y = (Y.shape[1] == 1) and (set(np.unique(Y).tolist()).issubset({0.0, 1.0}))
    fold_counts = []
    splits = []
    for g in fold_groups:
        te_mask = np.isin(directions, g)
        tr_idx = np.where(~te_mask)[0]
        te_idx = np.where(te_mask)[0]
        info = {"dirs": list(g), "n_train": int(len(tr_idx)), "n_test": int(len(te_idx))}
        if is_binary_y:
            n_pos = int(np.sum(Y[te_idx] == 1.0))
            n_neg = int(len(te_idx) - n_pos)
            info["n_pos_test"] = n_pos
            info["n_neg_test"] = n_neg
            if n_pos == 0 or n_neg == 0:
                raise RuntimeError(f"Degenerate single-class OOD fold {g}: {info}")
        fold_counts.append(info)
        splits.append((tr_idx, te_idx))

    caps = list(capacities)
    max_cap = max(caps)
    template_suite = build_constructor_suite(capacity=max_cap, include_m2=True, seed=seed, fit_full_blocks=True)
    template_suite.append(AdaptiveTensionConstructor(capacity=max_cap, seed=seed, fit_full_blocks=True))
    internal_names = [ct.name for ct in template_suite]
    fold_r2: Dict[str, List[List[float]]] = {m: [] for m in internal_names}
    fold_aucc: Dict[str, List[float]] = {m: [] for m in internal_names}
    fold_eff_rank: Dict[str, List[float]] = {m: [] for m in internal_names}

    for f_idx, (tr_idx, te_idx) in enumerate(splits):
        suite = build_constructor_suite(
            capacity=max_cap, include_m2=True, seed=seed + f_idx, fit_full_blocks=True
        )
        suite.append(AdaptiveTensionConstructor(capacity=max_cap, seed=seed + f_idx, fit_full_blocks=True))
        A_tr, A_te = A[tr_idx], A[te_idx]
        B_tr, B_te = B[tr_idx], B[te_idx]
        C_tr, C_te = C[tr_idx], C[te_idx]
        Y_tr, Y_te = Y[tr_idx], Y[te_idx]

        for ctor in suite:
            Z_tr_full = ctor.fit_transform(A_tr, B_tr, C_tr)
            Z_te_full = ctor.transform(A_te, B_te, C_te)
            r2_curve: List[float] = []
            for c in caps:
                Z_tr = ctor.slice_representation(Z_tr_full, c)
                Z_te = ctor.slice_representation(Z_te_full, c)
                check_capacity_contract(ctor, Z_tr, len(tr_idx), c)
                check_capacity_contract(ctor, Z_te, len(te_idx), c)
                ev = evaluate_regression_readout(Z_tr, Z_te, Y_tr, Y_te)
                r2_curve.append(float(ev["r2"]))
                if c == max_cap:
                    fold_eff_rank[ctor.name].append(effective_rank(Z_te))
            fold_r2[ctor.name].append(r2_curve)
            fold_aucc[ctor.name].append(aucc(caps, r2_curve))

    models_out: Dict[str, Any] = {}
    for m in internal_names:
        pub_name = _rename_model_for_pair(m, name_a, name_b, name_c)
        r2_arr = np.asarray(fold_r2[m], dtype=np.float64)
        aucc_arr = np.asarray(fold_aucc[m], dtype=np.float64)
        models_out[pub_name] = {
            "r2_curve": r2_arr.mean(axis=0).tolist(),
            "r2_std_curve": r2_arr.std(axis=0).tolist(),
            "aucc_r2_mean": float(aucc_arr.mean()),
            "aucc_r2_std": float(aucc_arr.std()),
            "effective_rank_at_max_c": float(np.mean(fold_eff_rank[m])),
        }

    def _z_ood_factory(a_tr, b_tr, a_te, b_te, _y_tr, _y_te):
        ct = build_constructor_suite(capacity=max_cap, include_m2=False, seed=seed)[-1]
        return ct.fit_transform(a_tr, b_tr), ct.transform(a_te, b_te)

    leakage_canary = verify_no_target_leakage(_z_ood_factory, A, B, Y, seed=seed + 111)
    return {
        "n_folds": len(splits),
        "fold_counts": fold_counts,
        "capacities": caps,
        "leakage_canary": leakage_canary,
        "models": models_out,
    }


def _fit_transform_tension_blocks(
    A_tr: np.ndarray,
    B_tr: np.ndarray,
    A_te: np.ndarray,
    B_te: np.ndarray,
    max_cap: int,
    seed: int,
    reg: float = 0.25,
    n_anchors: int = 32,
) -> Dict[str, tuple]:
    """Compute all unsupervised Z_Tension constituent blocks on one train/test split."""
    sc_a, s_a, As_tr = _fit_scaler_and_scale(A_tr)
    sc_b, s_b, Bs_tr = _fit_scaler_and_scale(B_tr)
    As_te = _apply_scaler(A_te, sc_a, s_a)
    Bs_te = _apply_scaler(B_te, sc_b, s_b)

    k_cca = max(max_cap, min(32, A_tr.shape[1], B_tr.shape[1]))
    mx, my, Wx, Wy, corrs = _fit_rcca(As_tr, Bs_tr, k_cca, reg=reg)
    ua_tr, ub_tr = (As_tr - mx) @ Wx, (Bs_tr - my) @ Wy
    ua_te, ub_te = (As_te - mx) @ Wx, (Bs_te - my) @ Wy

    G_tr = 0.5 * (ua_tr[:, :max_cap] + ub_tr[:, :max_cap])
    G_te = 0.5 * (ua_te[:, :max_cap] + ub_te[:, :max_cap])

    k_cob = min(32, ua_tr.shape[1])
    c_k = corrs[:k_cob]
    w_cob = np.sqrt(np.maximum(0.0, c_k) * np.maximum(0.0, 1.0 - c_k)) / np.sqrt(
        2.0 * np.maximum(1.0 - c_k, 0.05)
    )
    cob_tr = (ua_tr[:, :k_cob] - ub_tr[:, :k_cob]) * w_cob[None, :]
    cob_te = (ua_te[:, :k_cob] - ub_te[:, :k_cob]) * w_cob[None, :]

    r_b2a = fit_fast_ridge_loocv(Bs_tr, As_tr, alphas=ALPHAS)
    r_a2b = fit_fast_ridge_loocv(As_tr, Bs_tr, alphas=ALPHAS)
    res_a_tr = As_tr - predict_fast_ridge(Bs_tr, r_b2a)
    res_a_te = As_te - predict_fast_ridge(Bs_te, r_b2a)
    res_b_tr = Bs_tr - predict_fast_ridge(As_tr, r_a2b)
    res_b_te = Bs_te - predict_fast_ridge(As_te, r_a2b)

    rng = np.random.default_rng(seed)
    n_anc = min(n_anchors, As_tr.shape[0])
    anc_idx = rng.choice(As_tr.shape[0], size=n_anc, replace=False)
    anc_a, anc_b = As_tr[anc_idx], Bs_tr[anc_idx]
    rel_tr = _pairwise_sqdist(As_tr, anc_a) - _pairwise_sqdist(Bs_tr, anc_b)
    rel_te = _pairwise_sqdist(As_te, anc_a) - _pairwise_sqdist(Bs_te, anc_b)

    # Spectral-normalize each block identically to TensionSubstrateConstructor
    raw_blocks = {
        "Block_Coboundary": (cob_tr, cob_te),
        "Block_ResA": (res_a_tr, res_a_te),
        "Block_ResB": (res_b_tr, res_b_te),
        "Block_RelDiff": (rel_tr, rel_te),
    }
    normed = {}
    out: Dict[str, tuple] = {"G_only": (G_tr, G_te)}
    for bname, (b_tr, b_te) in raw_blocks.items():
        b_mean, b_scale, nb_tr = _fit_spectral_block(b_tr)
        nb_te = _apply_spectral_block(b_te, b_mean, b_scale)
        normed[bname] = (nb_tr, nb_te)
        p_mean, p_V = _fit_pca_proj(nb_tr, max_cap)
        out[bname] = (_apply_pca_proj(nb_tr, p_mean, p_V), _apply_pca_proj(nb_te, p_mean, p_V))

    # Store full-capacity G + ResA and G + all-4 blocks for 50/50 slicing
    ra_tr, ra_te = out["Block_ResA"]
    out["_G_ResA_full"] = (np.hstack([G_tr, ra_tr]), np.hstack([G_te, ra_te]))
    all_tr = np.hstack([normed[k][0] for k in ("Block_Coboundary", "Block_ResA", "Block_ResB", "Block_RelDiff")])
    all_te = np.hstack([normed[k][1] for k in ("Block_Coboundary", "Block_ResA", "Block_ResB", "Block_RelDiff")])
    t_mean, t_V = _fit_pca_proj(all_tr, max_cap)
    t_tr = _apply_pca_proj(all_tr, t_mean, t_V)
    t_te = _apply_pca_proj(all_te, t_mean, t_V)
    out["_G_AllT_full"] = (np.hstack([G_tr, t_tr]), np.hstack([G_te, t_te]))
    return out


def _slice_half_pair(Z: np.ndarray, max_cap: int, c: int) -> np.ndarray:
    k_g = 1 if c <= 1 else max(1, c // 2)
    k_t = c - k_g
    return np.hstack([Z[:, :k_g], Z[:, max_cap : max_cap + k_t]])


def _run_tension_block_ablation(
    A: np.ndarray,
    B: np.ndarray,
    Y: np.ndarray,
    capacities: Sequence[int] = (2, 4, 8, 16, 32),
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Unsupervised ablation isolating each of Z_Tension's four disagreement blocks plus Z_Tension_Gated."""
    caps = list(capacities)
    max_cap = max(caps)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    variant_names = [
        "G_only",
        "Block_Coboundary",
        "Block_ResA",
        "Block_ResB",
        "Block_RelDiff",
        "G_plus_ResA",
        "Z_Tension_Full",
        "Z_Tension_Gated",
        "Z_Adaptive",
    ]
    fold_r2: Dict[str, List[List[float]]] = {v: [] for v in variant_names}
    fold_aucc: Dict[str, List[float]] = {v: [] for v in variant_names}
    gate_diags: List[Dict[str, float]] = []
    adaptive_diags: List[Dict[str, float]] = []

    for f_idx, (tr_idx, te_idx) in enumerate(kf.split(A)):
        blocks = _fit_transform_tension_blocks(
            A[tr_idx], B[tr_idx], A[te_idx], B[te_idx], max_cap=max_cap, seed=seed + f_idx
        )
        gated_ctor = TensionSubstrateConstructor(
            max_cap, variant="gated", pair="NM1", seed=seed + f_idx, fit_full_blocks=True
        )
        zg_tr_full = gated_ctor.fit_transform(A[tr_idx], B[tr_idx])
        zg_te_full = gated_ctor.transform(A[te_idx], B[te_idx])
        if gated_ctor.gate_diagnostics_ is not None:
            gate_diags.append(gated_ctor.gate_diagnostics_)

        adap_ctor = AdaptiveTensionConstructor(
            max_cap, seed=seed + f_idx, fit_full_blocks=True
        )
        za_tr_full = adap_ctor.fit_transform(A[tr_idx], B[tr_idx])
        za_te_full = adap_ctor.transform(A[te_idx], B[te_idx])
        if adap_ctor.adaptive_diagnostics_ is not None:
            adaptive_diags.append(adap_ctor.adaptive_diagnostics_)

        Y_tr, Y_te = Y[tr_idx], Y[te_idx]
        for v in variant_names:
            if v == "G_plus_ResA":
                Z_tr_full, Z_te_full = blocks["_G_ResA_full"]
                is_split = True
            elif v == "Z_Tension_Full":
                Z_tr_full, Z_te_full = blocks["_G_AllT_full"]
                is_split = True
            elif v == "Z_Tension_Gated":
                Z_tr_full, Z_te_full = zg_tr_full, zg_te_full
                is_split = True
            elif v == "Z_Adaptive":
                Z_tr_full, Z_te_full = za_tr_full, za_te_full
                is_split = False
            else:
                Z_tr_full, Z_te_full = blocks[v]
                is_split = False

            r2_curve: List[float] = []
            for c in caps:
                if v == "Z_Adaptive":
                    Z_tr = adap_ctor.slice_representation(Z_tr_full, c)
                    Z_te = adap_ctor.slice_representation(Z_te_full, c)
                elif is_split:
                    Z_tr = _slice_half_pair(Z_tr_full, max_cap, c)
                    Z_te = _slice_half_pair(Z_te_full, max_cap, c)
                else:
                    Z_tr = Z_tr_full[:, :c]
                    Z_te = Z_te_full[:, :c]
                ev = evaluate_regression_readout(Z_tr, Z_te, Y_tr, Y_te)
                r2_curve.append(float(ev["r2"]))
            fold_r2[v].append(r2_curve)
            fold_aucc[v].append(aucc(caps, r2_curve))

    variants_out = {}
    for v in variant_names:
        r2_arr = np.asarray(fold_r2[v], dtype=np.float64)
        aucc_arr = np.asarray(fold_aucc[v], dtype=np.float64)
        variants_out[v] = {
            "r2_curve": r2_arr.mean(axis=0).tolist(),
            "aucc_r2_mean": float(aucc_arr.mean()),
            "aucc_r2_std": float(aucc_arr.std()),
        }

    # Leakage canaries on Block_ResA, G_plus_ResA, and Z_Tension_Gated
    def _res_a_factory(a_tr, b_tr, a_te, b_te, _y_tr, _y_te):
        return _fit_transform_tension_blocks(a_tr, b_tr, a_te, b_te, max_cap=max_cap, seed=seed)["Block_ResA"]

    def _g_res_a_factory(a_tr, b_tr, a_te, b_te, _y_tr, _y_te):
        zt, ze = _fit_transform_tension_blocks(a_tr, b_tr, a_te, b_te, max_cap=max_cap, seed=seed)["_G_ResA_full"]
        return _slice_half_pair(zt, max_cap, max_cap), _slice_half_pair(ze, max_cap, max_cap)

    def _gated_factory(a_tr, b_tr, a_te, b_te, _y_tr, _y_te):
        ct = TensionSubstrateConstructor(max_cap, variant="gated", pair="NM1", seed=seed, fit_full_blocks=True)
        return ct.fit_transform(a_tr, b_tr), ct.transform(a_te, b_te)

    def _adaptive_factory(a_tr, b_tr, a_te, b_te, _y_tr, _y_te):
        ct = AdaptiveTensionConstructor(max_cap, seed=seed, fit_full_blocks=True)
        return (
            ct.slice_representation(ct.fit_transform(a_tr, b_tr), max_cap),
            ct.slice_representation(ct.transform(a_te, b_te), max_cap),
        )

    canaries = {
        "Block_ResA": verify_no_target_leakage(_res_a_factory, A, B, Y, seed=seed + 211),
        "G_plus_ResA": verify_no_target_leakage(_g_res_a_factory, A, B, Y, seed=seed + 223),
        "Z_Tension_Gated": verify_no_target_leakage(_gated_factory, A, B, Y, seed=seed + 227),
        "Z_Adaptive": verify_no_target_leakage(_adaptive_factory, A, B, Y, seed=seed + 229),
    }
    avg_gates = (
        {k: float(np.mean([d[k] for d in gate_diags])) for k in gate_diags[0]}
        if gate_diags
        else {}
    )
    avg_adaptive = (
        {k: float(np.mean([d[k] for d in adaptive_diags])) for k in adaptive_diags[0]}
        if adaptive_diags
        else {}
    )
    return {
        "capacities": caps,
        "variants": variants_out,
        "gate_diagnostics": avg_gates,
        "adaptive_diagnostics": avg_adaptive,
        "canaries": canaries,
    }


def _print_triad_summary(title: str, res: Dict[str, Any]) -> None:
    print(f"\n=== {title} ===")
    if "model_training_summary" in res:
        ms = res["model_training_summary"]["mean"]
        print(
            f"  RNN dynamics OOF R^2={ms['test_dyn_r2']:.4f} "
            f"(vel={ms['test_vel_r2']:.4f}, force={ms['test_force_r2']:.4f}, "
            f"train={ms['train_dyn_r2']:.4f})"
        )
    print(
        f"  leakage canary shuffled R^2={res['leakage_canary']['shuffled_target_r2']:.4f} "
        f"(pass={res['leakage_canary']['passed']})"
    )
    for pk, pg in res["pairwise_geometry"].items():
        print(
            f"  geom[{pk:<12}]: CKA={pg['linear_cka']:.3f} | RDM={pg['rdm_spearman']:.3f} | "
            f"kNN15={pg['knn15_jaccard']:.3f}"
        )
    bc = res["body_conditioned_concordance"]
    print(
        f"  body-conditioned (A⊥B vs M⊥B): CKA={bc['residual_linear_cka']:.3f} | "
        f"RDM={bc['residual_rdm_spearman']:.3f} | kNN15={bc['residual_knn15_jaccard']:.3f} | "
        f"body_mediated_cka_frac={bc['body_mediated_cka_frac']:.3f}"
    )
    for gk, gd in res["gate_diagnostics"].items():
        if gd:
            print(
                f"  gates[{gk}]: r2_b2a={gd['r2_oof_b2a']:.3f} (w={gd['w_res_a']:.2f}) | "
                f"r2_a2b={gd['r2_oof_a2b']:.3f} (w={gd['w_res_b']:.2f}) | "
                f"c_top4={gd['mean_c_oof_top4']:.3f} (w_cob={gd['w_cob_block']:.1f})"
            )
    for ak, ad in res.get("adaptive_diagnostics", {}).items():
        if ad:
            print(
                f"  adaptive[{ak}]: frac_g={ad['frac_g']:.3f} | "
                f"eta_euc_a={ad['eta_euc_a']:.3f} (high={ad['high_hubness_a']:.1f}) | "
                f"eta_euc_b={ad['eta_euc_b']:.3f} (high={ad['high_hubness_b']:.1f})"
            )
    print(f"  {'Model':<38} {'AUCC':>8} {'Std':>7} {'EffRank':>8}")
    for name, m in res["models"].items():
        print(
            f"  {name:<38} {m['aucc_r2_mean']:>8.4f} {m['aucc_r2_std']:>7.4f} "
            f"{m['effective_rank_at_max_c']:>8.2f}"
        )


def run_embodied_audit(
    cache_path: Optional[Path] = None,
    out_path: Optional[Path] = None,
    force_refresh: bool = False,
    seed: int = 42,
    skip_real_data: bool = False,
) -> Dict[str, Any]:
    """Execute Experiments 1 (2-link arm), 2a/2b (Area2_Bump + controls + ablation), and 3 (spectral RSA)."""
    out: Dict[str, Any] = {}

    # Experiment 1: Closed-loop 2-link bumped biomechanical arm calibration
    sim = simulate_bumped_arm_dataset(n_trials=320, seed=seed)
    exp1_cons = audit_pair(
        sim["A_observer"],
        sim["B_proprio"],
        sim["Y_unperturbed_vel"],
        C=sim["C_kinematic"],
        capacities=[2, 4, 8, 16],
        n_splits=5,
        seed=seed,
        name_a="Observer",
        name_b="Proprio",
        name_c="Kinematic",
    )
    exp1_bump = audit_pair(
        sim["A_observer"],
        sim["B_proprio"],
        sim["Y_bump_error"],
        C=sim["C_kinematic"],
        capacities=[2, 4, 8, 16],
        n_splits=5,
        seed=seed,
        name_a="Observer",
        name_b="Proprio",
        name_c="Kinematic",
    )
    out["exp1_arm2link_unperturbed_vel"] = exp1_cons
    out["exp1_arm2link_bump_error"] = exp1_bump
    _print_audit_summary("Exp 1a — 2-Link Arm Unperturbed Reach Velocity (Null)", exp1_cons)
    _print_audit_summary("Exp 1b — 2-Link Arm Post-Bump Control Error (Disagreement)", exp1_bump)

    if skip_real_data:
        return out

    # Experiment 2: Real macaque NLB'21 Area2_Bump (DANDI:000127)
    data = load_area2_bump(cache_path=cache_path, force_refresh=force_refresh)
    n_trials, n_bins, n_units = data["spikes"].shape
    bytes_mb = float(data["bytes_fetched_mb"][0])
    n_passive = int(np.sum(data["is_passive"]))
    n_active = n_trials - n_passive
    print(
        f"\nLoaded NLB'21 Area2_Bump: {n_trials} trials ({n_active} active, {n_passive} passive), "
        f"{n_bins} bins x {n_units} neurons (cached/streamed {bytes_mb:.2f} MB)"
    )

    id_feats = inverse_dynamics_2link_features(data["hand_pos"], data["hand_vel"], dt=0.02)

    # Bins cover [-100 ms, +300 ms] in 20 ms steps (20 bins: 0..4 pre, 5..19 post).
    # Exp 2a: Strictly causal early window [0:9] ([-100, +80] ms) -> future [10:18] ([+100, +260] ms)
    A_2a = _standardize_view(_flatten_window(data["spikes"], 0, 9))
    B_2a = _standardize_view(
        np.concatenate(
            [
                _flatten_window(data["muscle_len"], 0, 9),
                _flatten_window(data["muscle_vel"], 0, 9),
                _flatten_window(data["joint_ang"], 0, 9),
                _flatten_window(data["joint_vel"], 0, 9),
                _flatten_window(id_feats, 0, 9),
            ],
            axis=1,
        )
    )
    C_2a = _standardize_view(
        np.concatenate(
            [
                _flatten_window(data["hand_pos"], 0, 9),
                _flatten_window(data["hand_vel"], 0, 9),
                _flatten_window(data["force"], 0, 9),
            ],
            axis=1,
        )
    )
    Y_2a = _standardize_view(
        np.concatenate(
            [
                _flatten_window(data["hand_vel"], 10, 18),
                _flatten_window(data["force"], 10, 18),
            ],
            axis=1,
        )
    )
    exp2a = audit_pair(
        A_2a,
        B_2a,
        Y_2a,
        C=C_2a,
        capacities=[2, 4, 8, 16, 32],
        n_splits=5,
        seed=seed,
        name_a="Area2",
        name_b="Proprio2Link",
        name_c="Kinematic",
    )
    out["exp2a_area2_future_dynamics"] = exp2a
    _print_audit_summary("Exp 2a — Area2_Bump Future Post-Onset Velocity+Force (Causal)", exp2a)

    # Exp 2b: Active reach vs. passive bump regime decoding from [0, +160] ms
    A_2b = _standardize_view(_flatten_window(data["spikes"], 5, 13))
    B_2b = _standardize_view(
        np.concatenate(
            [
                _flatten_window(data["muscle_len"], 5, 13),
                _flatten_window(data["joint_ang"], 5, 13),
                _flatten_window(id_feats, 5, 13),
            ],
            axis=1,
        )
    )
    C_2b = _standardize_view(
        np.concatenate(
            [
                _flatten_window(data["hand_vel"], 5, 13),
                _flatten_window(data["force"], 5, 13),
            ],
            axis=1,
        )
    )
    Y_2b = data["is_passive"].astype(np.float64)[:, None]
    exp2b = audit_pair(
        A_2b,
        B_2b,
        Y_2b,
        C=C_2b,
        capacities=[2, 4, 8, 16, 32],
        n_splits=5,
        seed=seed,
        name_a="Area2",
        name_b="Proprio2Link",
        name_c="Kinematic",
    )
    out["exp2b_area2_active_vs_passive"] = exp2b
    _print_audit_summary("Exp 2b — Area2_Bump Active vs. Passive Regime ([0, +160] ms)", exp2b)

    # Upgrade #1: Pre-onset [-100, 0] ms vs. strictly post-onset [+20, +160] ms + leave-2-dir OOD
    A_pre = _standardize_view(_flatten_window(data["spikes"], 0, 5))
    B_pre = _standardize_view(
        np.concatenate(
            [
                _flatten_window(data["muscle_len"], 0, 5),
                _flatten_window(data["joint_ang"], 0, 5),
                _flatten_window(id_feats, 0, 5),
            ],
            axis=1,
        )
    )
    C_pre = _standardize_view(
        np.concatenate(
            [
                _flatten_window(data["hand_vel"], 0, 5),
                _flatten_window(data["force"], 0, 5),
            ],
            axis=1,
        )
    )
    exp2b_pre = audit_pair(
        A_pre,
        B_pre,
        Y_2b,
        C=C_pre,
        capacities=[2, 4, 8, 16, 32],
        n_splits=5,
        seed=seed,
        name_a="Area2",
        name_b="Proprio2Link",
        name_c="Kinematic",
    )
    _print_audit_summary("Exp 2b Control — Pre-Onset Hold/Prep ([-100, 0] ms)", exp2b_pre)

    A_post = _standardize_view(_flatten_window(data["spikes"], 6, 13))
    B_post = _standardize_view(
        np.concatenate(
            [
                _flatten_window(data["muscle_len"], 6, 13),
                _flatten_window(data["joint_ang"], 6, 13),
                _flatten_window(id_feats, 6, 13),
            ],
            axis=1,
        )
    )
    C_post = _standardize_view(
        np.concatenate(
            [
                _flatten_window(data["hand_vel"], 6, 13),
                _flatten_window(data["force"], 6, 13),
            ],
            axis=1,
        )
    )
    exp2b_post = audit_pair(
        A_post,
        B_post,
        Y_2b,
        C=C_post,
        capacities=[2, 4, 8, 16, 32],
        n_splits=5,
        seed=seed,
        name_a="Area2",
        name_b="Proprio2Link",
        name_c="Kinematic",
    )
    _print_audit_summary("Exp 2b Control — Strictly Post-Onset ([+20, +160] ms)", exp2b_post)

    ood_2b = _run_leave_2_directions_out_ood(
        A_post, B_post, C_post, Y_2b, data["directions"], capacities=[2, 4, 8, 16, 32], seed=seed
    )
    _print_ood_summary("Exp 2b OOD — Leave-2-Directions-Out ([+20, +160] ms, is_passive)", ood_2b)

    ood_2a = _run_leave_2_directions_out_ood(
        A_2a, B_2a, C_2a, Y_2a, data["directions"], capacities=[2, 4, 8, 16, 32], seed=seed
    )
    _print_ood_summary("Exp 2a OOD — Leave-2-Directions-Out (Causal Future Vel+Force)", ood_2a)

    out["exp2b_controls"] = {
        "pre_onset_m100_0ms": exp2b_pre,
        "post_onset_20_160ms": exp2b_post,
        "ood_leave_2_dirs_exp2b_post": ood_2b,
        "ood_leave_2_dirs_exp2a_causal": ood_2a,
    }

    # Upgrade #3: Unsupervised 4-block disagreement ablation
    abl_2b = _run_tension_block_ablation(A_post, B_post, Y_2b, capacities=[2, 4, 8, 16, 32], n_splits=5, seed=seed)
    _print_ablation_summary("Exp 2b Block Ablation — Strictly Post-Onset ([+20, +160] ms, is_passive)", abl_2b)
    abl_2a = _run_tension_block_ablation(A_2a, B_2a, Y_2a, capacities=[2, 4, 8, 16, 32], n_splits=5, seed=seed)
    _print_ablation_summary("Exp 2a Block Ablation — Causal Future Vel+Force", abl_2a)
    out["exp2b_block_ablation"] = {"exp2b_post_onset": abl_2b, "exp2a_causal_future": abl_2a}

    # Dual-side spectral RSA audit + Area2 Euclidean metric check
    spec_res = audit_spectral_rsa(
        A_2b,
        B_2b,
        labels=data["directions"],
        metric_x="cosine",
        metric_y="euclidean",
        sample_sizes=[32, 64, 128, 256, n_trials],
        n_classes=8,
        n_subsamples=15,
        n_perms=60,
        seed=seed,
    )
    vx_euc = pairwise_distance_vector(A_2b, metric="euclidean")
    vy_euc = pairwise_distance_vector(B_2b, metric="euclidean")
    rx_euc, dx_euc = centered_midranks(vx_euc)
    ry_euc, _ = centered_midranks(vy_euc)
    euc_rsa = float(
        np.dot(rx_euc / float(np.linalg.norm(rx_euc)), ry_euc / float(np.linalg.norm(ry_euc)))
    )
    euc_check = {
        "full_rsa_euclidean": euc_rsa,
        "eta_x_euclidean": vertex_hubness_energy(rx_euc, n_trials),
        "delta_x_euclidean": dx_euc,
        "row_sum_alignment_euclidean": row_sum_alignment(rx_euc, ry_euc, n_trials),
    }
    out["exp3_area2_t3a_spectral_rsa"] = spec_res
    out["exp3_euclidean_check"] = euc_check
    _print_spectral_summary("Exp 3 — Dual-Side Spectral RSA (Area2 vs. Proprio2Link)", spec_res, euc_check)

    # Experiment 4: True 3-Way Brain / Body / Learned Sensorimotor RNN Concordance
    oof_cache: Dict[str, np.ndarray] = {}
    base_rnn_post = make_oof_rnn_provider(data, window_start=6, window_end=13, hidden_dim=32, epochs=90, seed=seed)

    def _rnn_post_capturing(tr_idx: np.ndarray, te_idx: np.ndarray, fold_idx: int):
        M_tr, M_te, meta = base_rnn_post(tr_idx, te_idx, fold_idx)
        if "M_oof_post" not in oof_cache:
            oof_cache["M_oof_post"] = np.zeros((n_trials, M_te.shape[1]), dtype=np.float64)
        oof_cache["M_oof_post"][te_idx] = M_te
        return M_tr, M_te, meta

    exp4a = audit_triad(
        A_post,
        B_post,
        M=None,
        Y=Y_2b,
        capacities=[2, 4, 8, 16, 32],
        n_splits=5,
        seed=seed,
        name_a="Brain",
        name_b="Body",
        name_m="RNN",
        fold_model_fn=_rnn_post_capturing,
    )
    _print_triad_summary("Exp 4a — 3-Way Brain/Body/RNN Active vs. Passive ([+20, +160] ms)", exp4a)

    # Leave-2-directions-out OOD splits (same 4 disjoint pairs as Exp 2b OOD)
    ood_groups = [(0, 1), (2, 3), (4, 5), (6, 7)]
    ood_splits = [
        (
            np.where(~np.isin(data["directions"], g))[0],
            np.where(np.isin(data["directions"], g))[0],
        )
        for g in ood_groups
    ]
    exp4b = audit_triad(
        A_post,
        B_post,
        M=None,
        Y=Y_2b,
        capacities=[2, 4, 8, 16, 32],
        custom_splits=ood_splits,
        seed=seed,
        name_a="Brain",
        name_b="Body",
        name_m="RNN",
        fold_model_fn=make_oof_rnn_provider(data, window_start=6, window_end=13, hidden_dim=32, epochs=90, seed=seed + 13),
    )
    _print_triad_summary("Exp 4b — 3-Way OOD Leave-2-Dirs ([+20, +160] ms, is_passive)", exp4b)

    exp4c = audit_triad(
        A_2a,
        B_2a,
        M=None,
        Y=Y_2a,
        capacities=[2, 4, 8, 16, 32],
        n_splits=5,
        seed=seed,
        name_a="Brain",
        name_b="Body",
        name_m="RNN",
        fold_model_fn=make_oof_rnn_provider(data, window_start=0, window_end=9, hidden_dim=32, epochs=90, seed=seed + 29),
    )
    _print_triad_summary("Exp 4c — 3-Way Causal Future Dynamics ([-100, +80] -> [+100, +260] ms)", exp4c)

    # Spectral RSA check on Brain (Area2 cosine) vs. learned RNN hidden states (Euclidean)
    M_oof_post = oof_cache["M_oof_post"]
    exp4d = audit_spectral_rsa(
        A_post,
        M_oof_post,
        labels=data["directions"],
        metric_x="cosine",
        metric_y="euclidean",
        sample_sizes=[32, 64, 128, 256, n_trials],
        n_classes=8,
        n_subsamples=15,
        n_perms=60,
        seed=seed,
    )
    _print_spectral_summary(
        "Exp 4d — Dual-Side Spectral RSA (Brain vs. Learned RNN)",
        exp4d,
        euc_check,
    )
    out["exp4_triad_area2_body_rnn"] = {
        "exp4a_active_vs_passive_post": exp4a,
        "exp4b_ood_leave_2_dirs_post": exp4b,
        "exp4c_causal_future_dynamics": exp4c,
        "exp4d_brain_model_spectral_rsa": exp4d,
    }

    out_file = Path(out_path) if out_path is not None else DEFAULT_RECEIPT_PATH
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved receipt to {out_file}")
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run Genesis Embodied NeuroAI audit (2-link arm + NLB'21 Area2_Bump + spectral RSA)."
    )
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE_PATH, help="Area2_Bump .npz cache path")
    parser.add_argument("--out", type=Path, default=DEFAULT_RECEIPT_PATH, help="Output JSON receipt path")
    parser.add_argument("--force-refresh", action="store_true", help="Re-stream Area2_Bump from DANDI")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--skip-real-data", action="store_true", help="Run Experiment 1 (2-link arm) only")
    args = parser.parse_args(argv)
    run_embodied_audit(
        cache_path=args.cache,
        out_path=args.out,
        force_refresh=args.force_refresh,
        seed=args.seed,
        skip_real_data=args.skip_real_data,
    )


if __name__ == "__main__":
    main()
