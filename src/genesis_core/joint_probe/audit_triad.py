"""Dataset-agnostic 3-way concordance audit (`Brain / Body / Model`) and CLI."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.model_selection import KFold

from .audit_pair import (
    _git_short_head,
    _load_matrix,
    check_capacity_contract,
    verify_no_target_leakage,
)
from .constructors import (
    ALPHAS,
    AdaptiveTensionConstructor,
    ConcatConstructor,
    ConsensusCCAConstructor,
    SingleViewConstructor,
    TensionSubstrateConstructor,
    _apply_pca_proj,
    _apply_scaler,
    _fit_pca_proj,
    _fit_scaler_and_scale,
)
from .metrics import (
    aucc,
    effective_rank,
    evaluate_regression_readout,
    fit_fast_ridge_loocv,
    knn_jaccard,
    linear_cka,
    predict_fast_ridge,
    predictive_concordance,
    rdm_spearman,
)

FoldModelFn = Callable[
    [np.ndarray, np.ndarray, int],
    Tuple[np.ndarray, np.ndarray, Dict[str, Any]],
]


def _as_2d(arr: np.ndarray, label: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim == 1:
        out = out[:, None]
    if out.ndim != 2:
        raise ValueError(f"Expected 1D or 2D array for {label}, got shape {out.shape}")
    return out


def _pair_geometry(
    X: np.ndarray,
    Y: np.ndarray,
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, float]:
    tr0, te0 = splits[0]
    n = X.shape[0]
    return {
        "linear_cka": linear_cka(X, Y),
        "rdm_spearman": rdm_spearman(X, Y),
        "knn15_jaccard": knn_jaccard(X, Y, k=min(15, max(1, n - 1))),
        "ridge_r2_X_to_Y": predictive_concordance(X[tr0], X[te0], Y[tr0], Y[te0]),
        "ridge_r2_Y_to_X": predictive_concordance(Y[tr0], Y[te0], X[tr0], X[te0]),
    }


def _avg_dicts(dicts: Sequence[Dict[str, float]]) -> Dict[str, float]:
    if not dicts:
        return {}
    keys = list(dicts[0].keys())
    return {k: float(np.mean([d[k] for d in dicts])) for k in keys}


def _fit_frobenius_pair(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te: np.ndarray,
    Y_te: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Concatenate two views after train-only StandardScaler + Frobenius normalization."""
    sc_x, s_x, Xs_tr = _fit_scaler_and_scale(X_tr)
    sc_y, s_y, Ys_tr = _fit_scaler_and_scale(Y_tr)
    Xs_te = _apply_scaler(X_te, sc_x, s_x)
    Ys_te = _apply_scaler(Y_te, sc_y, s_y)
    return np.hstack([Xs_tr, Ys_tr]), np.hstack([Xs_te, Ys_te])


def _fit_concat_three_way(
    A_tr: np.ndarray,
    B_tr: np.ndarray,
    M_tr: np.ndarray,
    A_te: np.ndarray,
    B_te: np.ndarray,
    M_te: np.ndarray,
    max_cap: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Frobenius-balanced 3-way concatenation `[A, B, M]` projected via train PCA."""
    sc_a, s_a, As_tr = _fit_scaler_and_scale(A_tr)
    sc_b, s_b, Bs_tr = _fit_scaler_and_scale(B_tr)
    sc_m, s_m, Ms_tr = _fit_scaler_and_scale(M_tr)
    As_te = _apply_scaler(A_te, sc_a, s_a)
    Bs_te = _apply_scaler(B_te, sc_b, s_b)
    Ms_te = _apply_scaler(M_te, sc_m, s_m)
    X_tr = np.hstack([As_tr, Bs_tr, Ms_tr])
    X_te = np.hstack([As_te, Bs_te, Ms_te])
    mu, V = _fit_pca_proj(X_tr, max_cap)
    return _apply_pca_proj(X_tr, mu, V), _apply_pca_proj(X_te, mu, V)


def audit_triad(
    A: np.ndarray,
    B: np.ndarray,
    M: Optional[np.ndarray],
    Y: np.ndarray,
    capacities: Optional[Sequence[int]] = None,
    n_splits: int = 5,
    custom_splits: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
    seed: int = 42,
    name_a: str = "Brain",
    name_b: str = "Body",
    name_m: str = "Model",
    fold_model_fn: Optional[FoldModelFn] = None,
) -> Dict[str, Any]:
    """Run matched-capacity 3-way concordance audit `(A, B, M) -> Y`.

    Separates direct alignment between `A` (e.g. neural population) and `M`
    (e.g. learned sensorimotor model) from alignment mediated by `B` (e.g.
    biomechanical body state) via out-of-fold ridge residualization, and
    compares single-view, pairwise, and triad `(A+B) <-> M` constructors under
    identical dimension budgets and zero target leakage.
    """
    A_arr = _as_2d(A, name_a)
    B_arr = _as_2d(B, name_b)
    Y_arr = _as_2d(Y, "Y")
    n = A_arr.shape[0]
    if B_arr.shape[0] != n or Y_arr.shape[0] != n:
        raise ValueError(
            f"Row count mismatch: {name_a}={A_arr.shape}, {name_b}={B_arr.shape}, Y={Y_arr.shape}"
        )

    M_static: Optional[np.ndarray] = None
    if fold_model_fn is None:
        if M is None:
            raise ValueError("Provide either static view M or fold_model_fn.")
        M_static = _as_2d(M, name_m)
        if M_static.shape[0] != n:
            raise ValueError(f"Row count mismatch: {name_m}={M_static.shape}, {name_a}={A_arr.shape}")

    if custom_splits is not None:
        splits = [(np.asarray(tr, dtype=int), np.asarray(te, dtype=int)) for tr, te in custom_splits]
    else:
        kf = KFold(n_splits=int(n_splits), shuffle=True, random_state=int(seed))
        splits = list(kf.split(A_arr))

    d_m_guess = M_static.shape[1] if M_static is not None else A_arr.shape[1]
    max_cap_allowed = max(2, min(n // 2, max(A_arr.shape[1], B_arr.shape[1], d_m_guess)))
    if capacities is None:
        raw_caps = [2, 4, 8, 16, 32]
        caps = [c for c in raw_caps if c <= max_cap_allowed] or [max(1, min(2, max_cap_allowed))]
    else:
        caps = sorted({int(c) for c in capacities if 1 <= int(c) <= max_cap_allowed})
        if not caps:
            raise ValueError(f"No valid capacities <= {max_cap_allowed} in {capacities}")
    max_cap = max(caps)

    # Canonical model names
    m_a = f"{name_a}_only"
    m_b = f"{name_b}_only"
    m_m = f"{name_m}_only"
    m_cca_am = f"Consensus_CCA_{name_a}_{name_m}"
    m_cat_am = f"Concat_{name_a}_{name_m}"
    m_zt_am = f"Z_Tension_{name_a}_{name_m}"
    m_zg_am = f"Z_Tension_Gated_{name_a}_{name_m}"
    m_za_am = f"Z_Adaptive_{name_a}_{name_m}"
    m_zs_am = f"Z_Tension_Shuffled_{name_a}_{name_m}"
    m_cat_abm = f"Concat_{name_a}_{name_b}_{name_m}"
    m_cca_abm = f"Consensus_CCA_{name_a}Plus{name_b}_{name_m}"
    m_zg_abm = f"Z_Tension_Gated_{name_a}Plus{name_b}_{name_m}"
    m_za_abm = f"Z_Adaptive_{name_a}Plus{name_b}_{name_m}"
    model_names = [
        m_a, m_b, m_m,
        m_cca_am, m_cat_am, m_zt_am, m_zg_am, m_za_am, m_zs_am,
        m_cat_abm, m_cca_abm, m_zg_abm, m_za_abm,
    ]

    fold_r2: Dict[str, List[List[float]]] = {k: [] for k in model_names}
    fold_rdm: Dict[str, List[List[float]]] = {k: [] for k in model_names}
    fold_aucc: Dict[str, List[float]] = {k: [] for k in model_names}
    fold_eff_rank: Dict[str, List[float]] = {k: [] for k in model_names}
    gate_diags_am: List[Dict[str, float]] = []
    gate_diags_abm: List[Dict[str, float]] = []
    adaptive_diags_am: List[Dict[str, float]] = []
    adaptive_diags_abm: List[Dict[str, float]] = []
    fold_model_meta: List[Dict[str, Any]] = []

    # Collect strictly OOF representations for geometry & body-conditioned concordance
    M_oof_accum: Optional[np.ndarray] = None
    res_A_oof = np.zeros_like(A_arr, dtype=np.float64)
    res_M_oof: Optional[np.ndarray] = None
    seen_te_mask = np.zeros(n, dtype=bool)
    first_fold_data: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None

    for f_idx, (tr_idx, te_idx) in enumerate(splits):
        A_tr, A_te = A_arr[tr_idx], A_arr[te_idx]
        B_tr, B_te = B_arr[tr_idx], B_arr[te_idx]
        Y_tr, Y_te = Y_arr[tr_idx], Y_arr[te_idx]

        if fold_model_fn is not None:
            M_tr, M_te, fmeta = fold_model_fn(tr_idx, te_idx, f_idx)
            M_tr = _as_2d(M_tr, f"{name_m}_tr")
            M_te = _as_2d(M_te, f"{name_m}_te")
            fold_model_meta.append(dict(fmeta))
        else:
            assert M_static is not None
            M_tr, M_te = M_static[tr_idx], M_static[te_idx]

        if M_oof_accum is None:
            M_oof_accum = np.zeros((n, M_te.shape[1]), dtype=np.float64)
            res_M_oof = np.zeros((n, M_te.shape[1]), dtype=np.float64)
        M_oof_accum[te_idx] = M_te
        seen_te_mask[te_idx] = True

        # Out-of-fold ridge residualization of A on B and M on B
        sc_a, s_a, As_tr = _fit_scaler_and_scale(A_tr)
        sc_b, s_b, Bs_tr = _fit_scaler_and_scale(B_tr)
        sc_m, s_m, Ms_tr = _fit_scaler_and_scale(M_tr)
        As_te = _apply_scaler(A_te, sc_a, s_a)
        Bs_te = _apply_scaler(B_te, sc_b, s_b)
        Ms_te = _apply_scaler(M_te, sc_m, s_m)

        rb2a = fit_fast_ridge_loocv(Bs_tr, As_tr, alphas=ALPHAS)
        rb2m = fit_fast_ridge_loocv(Bs_tr, Ms_tr, alphas=ALPHAS)
        res_A_oof[te_idx] = As_te - predict_fast_ridge(Bs_te, rb2a)
        assert res_M_oof is not None
        res_M_oof[te_idx] = Ms_te - predict_fast_ridge(Bs_te, rb2m)

        if f_idx == 0:
            first_fold_data = (A_tr, A_te, B_tr, B_te, M_tr, M_te)

        # Build Frobenius-balanced (A + B) joint view strictly on train
        AB_tr, AB_te = _fit_frobenius_pair(A_tr, B_tr, A_te, B_te)

        # Instantiate matched-capacity constructors
        f_seed = seed + f_idx
        c_a = SingleViewConstructor(max_cap, which="N", seed=f_seed)
        c_b = SingleViewConstructor(max_cap, which="M1", seed=f_seed)
        c_m = SingleViewConstructor(max_cap, which="M1", seed=f_seed)
        c_cca_am = ConsensusCCAConstructor(max_cap, seed=f_seed)
        c_cat_am = ConcatConstructor(max_cap, mode="NM1", seed=f_seed)
        c_zt_am = TensionSubstrateConstructor(max_cap, variant="full", pair="NM1", seed=f_seed, fit_full_blocks=True)
        c_zg_am = TensionSubstrateConstructor(max_cap, variant="gated", pair="NM1", seed=f_seed, fit_full_blocks=True)
        c_za_am = AdaptiveTensionConstructor(max_cap, seed=f_seed, fit_full_blocks=True)
        c_zs_am = TensionSubstrateConstructor(max_cap, variant="shuffled_T", pair="NM1", seed=f_seed, fit_full_blocks=True)
        c_cca_abm = ConsensusCCAConstructor(max_cap, seed=f_seed)
        c_zg_abm = TensionSubstrateConstructor(max_cap, variant="gated", pair="NM1", seed=f_seed, fit_full_blocks=True)
        c_za_abm = AdaptiveTensionConstructor(max_cap, seed=f_seed, fit_full_blocks=True)

        Z_cat_abm_tr, Z_cat_abm_te = _fit_concat_three_way(A_tr, B_tr, M_tr, A_te, B_te, M_te, max_cap)

        specs = [
            (m_a, c_a, c_a.fit_transform(A_tr, B_tr), c_a.transform(A_te, B_te)),
            (m_b, c_b, c_b.fit_transform(A_tr, B_tr), c_b.transform(A_te, B_te)),
            (m_m, c_m, c_m.fit_transform(A_tr, M_tr), c_m.transform(A_te, M_te)),
            (m_cca_am, c_cca_am, c_cca_am.fit_transform(A_tr, M_tr), c_cca_am.transform(A_te, M_te)),
            (m_cat_am, c_cat_am, c_cat_am.fit_transform(A_tr, M_tr), c_cat_am.transform(A_te, M_te)),
            (m_zt_am, c_zt_am, c_zt_am.fit_transform(A_tr, M_tr), c_zt_am.transform(A_te, M_te)),
            (m_zg_am, c_zg_am, c_zg_am.fit_transform(A_tr, M_tr), c_zg_am.transform(A_te, M_te)),
            (m_za_am, c_za_am, c_za_am.fit_transform(A_tr, M_tr), c_za_am.transform(A_te, M_te)),
            (m_zs_am, c_zs_am, c_zs_am.fit_transform(A_tr, M_tr), c_zs_am.transform(A_te, M_te)),
            (m_cat_abm, None, Z_cat_abm_tr, Z_cat_abm_te),
            (m_cca_abm, c_cca_abm, c_cca_abm.fit_transform(AB_tr, M_tr), c_cca_abm.transform(AB_te, M_te)),
            (m_zg_abm, c_zg_abm, c_zg_abm.fit_transform(AB_tr, M_tr), c_zg_abm.transform(AB_te, M_te)),
            (m_za_abm, c_za_abm, c_za_abm.fit_transform(AB_tr, M_tr), c_za_abm.transform(AB_te, M_te)),
        ]

        if c_zg_am.gate_diagnostics_ is not None:
            gate_diags_am.append(c_zg_am.gate_diagnostics_)
        if c_zg_abm.gate_diagnostics_ is not None:
            gate_diags_abm.append(c_zg_abm.gate_diagnostics_)
        if c_za_am.adaptive_diagnostics_ is not None:
            adaptive_diags_am.append(c_za_am.adaptive_diagnostics_)
        if c_za_abm.adaptive_diagnostics_ is not None:
            adaptive_diags_abm.append(c_za_abm.adaptive_diagnostics_)

        for mname, ctor, Z_tr_full, Z_te_full in specs:
            r2_curve: List[float] = []
            rdm_curve: List[float] = []
            for c in caps:
                if ctor is not None:
                    Z_tr = ctor.slice_representation(Z_tr_full, c)
                    Z_te = ctor.slice_representation(Z_te_full, c)
                    check_capacity_contract(ctor, Z_tr, len(tr_idx), c)
                    check_capacity_contract(ctor, Z_te, len(te_idx), c)
                else:
                    Z_tr = Z_tr_full[:, :c]
                    Z_te = Z_te_full[:, :c]
                    if Z_tr.shape != (len(tr_idx), c) or Z_te.shape != (len(te_idx), c):
                        raise ValueError(f"Capacity contract violated by {mname}")
                ev = evaluate_regression_readout(Z_tr, Z_te, Y_tr, Y_te)
                r2_curve.append(float(ev["r2"]))
                rdm_curve.append(float(ev["rdm_spearman"]))
                if c == max_cap:
                    fold_eff_rank[mname].append(effective_rank(Z_te))
            fold_r2[mname].append(r2_curve)
            fold_rdm[mname].append(rdm_curve)
            fold_aucc[mname].append(aucc(caps, r2_curve))

    # Pairwise geometry on full OOF index set
    assert M_oof_accum is not None and res_M_oof is not None
    eval_idx = np.where(seen_te_mask)[0]
    M_geom = M_static[eval_idx] if M_static is not None else M_oof_accum[eval_idx]
    A_geom = A_arr[eval_idx]
    B_geom = B_arr[eval_idx]
    # Use a deterministic split over eval_idx for ridge concordance summaries
    geom_kf = list(KFold(n_splits=min(5, len(eval_idx)), shuffle=True, random_state=seed).split(A_geom))
    pairwise_geometry = {
        f"{name_a}_{name_b}": _pair_geometry(A_geom, B_geom, geom_kf),
        f"{name_a}_{name_m}": _pair_geometry(A_geom, M_geom, geom_kf),
        f"{name_b}_{name_m}": _pair_geometry(B_geom, M_geom, geom_kf),
    }

    rA = res_A_oof[eval_idx]
    rM = res_M_oof[eval_idx]
    raw_am_cka = pairwise_geometry[f"{name_a}_{name_m}"]["linear_cka"]
    res_cka = linear_cka(rA, rM)
    body_conditioned = {
        "residual_linear_cka": res_cka,
        "residual_rdm_spearman": rdm_spearman(rA, rM),
        "residual_knn15_jaccard": knn_jaccard(rA, rM, k=min(15, max(1, len(eval_idx) - 1))),
        "body_mediated_cka_frac": float(1.0 - res_cka / max(raw_am_cka, 1e-8)),
    }

    models_out: Dict[str, Any] = {}
    for m in model_names:
        r2_arr = np.asarray(fold_r2[m], dtype=np.float64)
        rdm_arr = np.asarray(fold_rdm[m], dtype=np.float64)
        aucc_arr = np.asarray(fold_aucc[m], dtype=np.float64)
        models_out[m] = {
            "r2_curve": r2_arr.mean(axis=0).tolist(),
            "r2_std_curve": r2_arr.std(axis=0).tolist(),
            "rdm_curve": rdm_arr.mean(axis=0).tolist(),
            "aucc_r2_mean": float(aucc_arr.mean()),
            "aucc_r2_std": float(aucc_arr.std()),
            "effective_rank_at_max_c": float(np.mean(fold_eff_rank[m])),
        }

    # Label-shuffled leakage canary on Z_Tension_Gated_{A}Plus{B}_{M}
    # Uses static M if provided, or OOF M_oof_accum[eval_idx] if dynamic fold_model_fn was used
    AB_canary_base = np.hstack([A_geom, B_geom])

    def _triad_canary_factory(a_tr, m_tr, a_te, m_te, _y_tr, _y_te):
        d_a = A_geom.shape[1]
        ab_tr, ab_te = _fit_frobenius_pair(a_tr[:, :d_a], a_tr[:, d_a:], a_te[:, :d_a], a_te[:, d_a:])
        ct = TensionSubstrateConstructor(
            max_cap, variant="gated", pair="NM1", seed=seed, fit_full_blocks=True
        )
        return ct.fit_transform(ab_tr, m_tr), ct.transform(ab_te, m_te)

    leakage_canary = verify_no_target_leakage(
        _triad_canary_factory, AB_canary_base, M_geom, Y_arr[eval_idx], seed=seed + 307
    )

    out: Dict[str, Any] = {
        "provenance": {
            "git_commit": _git_short_head(Path(__file__).resolve().parents[1]),
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seed": int(seed),
            "n_samples": int(n),
            "n_splits": len(splits),
            "capacities": list(caps),
            "names": {"A": name_a, "B": name_b, "M": name_m},
            "shapes": {
                name_a: list(A_arr.shape),
                name_b: list(B_arr.shape),
                name_m: list(M_geom.shape),
                "Y": list(Y_arr.shape),
            },
            "oof_model_provided": fold_model_fn is not None,
        },
        "pairwise_geometry": pairwise_geometry,
        "body_conditioned_concordance": body_conditioned,
        "models": models_out,
        "gate_diagnostics": {
            m_zg_am: _avg_dicts(gate_diags_am),
            m_zg_abm: _avg_dicts(gate_diags_abm),
        },
        "adaptive_diagnostics": {
            m_za_am: _avg_dicts(adaptive_diags_am),
            m_za_abm: _avg_dicts(adaptive_diags_abm),
        },
        "leakage_canary": leakage_canary,
    }
    if fold_model_meta:
        numeric_keys = [
            k for k, v in fold_model_meta[0].items() if isinstance(v, (int, float))
        ]
        out["model_training_summary"] = {
            "folds": fold_model_meta,
            "mean": {k: float(np.mean([fm[k] for fm in fold_model_meta])) for k in numeric_keys},
            "std": {k: float(np.std([fm[k] for fm in fold_model_meta])) for k in numeric_keys},
        }
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run Genesis 3-way matched-capacity concordance audit on (A, B, M, Y) matrices."
    )
    parser.add_argument("--a", required=True, type=Path, help="Path to view A matrix (.npy/.csv/.tsv)")
    parser.add_argument("--b", required=True, type=Path, help="Path to view B matrix (.npy/.csv/.tsv)")
    parser.add_argument("--m", required=True, type=Path, help="Path to view M (model) matrix (.npy/.csv/.tsv)")
    parser.add_argument("--y", required=True, type=Path, help="Path to target matrix (.npy/.csv/.tsv)")
    parser.add_argument("--name-a", default="Brain", help="Label for view A")
    parser.add_argument("--name-b", default="Body", help="Label for view B")
    parser.add_argument("--name-m", default="Model", help="Label for view M")
    parser.add_argument("--capacities", default="2,4,8,16,32", help="Comma-separated capacities")
    parser.add_argument("--splits", type=int, default=5, help="Number of K-fold CV splits")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--out", default=None, type=Path, help="Optional JSON receipt output path")
    args = parser.parse_args(argv)

    caps = [int(tok.strip()) for tok in args.capacities.split(",") if tok.strip()]
    report = audit_triad(
        _load_matrix(args.a),
        _load_matrix(args.b),
        _load_matrix(args.m),
        _load_matrix(args.y),
        capacities=caps,
        n_splits=args.splits,
        seed=args.seed,
        name_a=args.name_a,
        name_b=args.name_b,
        name_m=args.name_m,
    )
    text = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"Wrote triad audit receipt to {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
