"""Dataset-agnostic cross-representation audit API and CLI.

Drop in any two paired representation matrices `A` (n, d_a) and `B` (n, d_b)
from two model families, layers, or modalities plus a paired target matrix/vector
`Y` (n,) or (n, d_y), and run the Genesis bounded-capacity control suite
(single views, consensus baselines, concatenation, local gating, shuffled null,
and tension substrate) with deterministic seeds and commit-stamped JSON receipts.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.model_selection import KFold

from .constructors import BaseConstructor, build_constructor_suite
from .metrics import (
    aucc,
    effective_rank,
    evaluate_regression_readout,
    fit_fast_ridge_loocv,
    knn_jaccard,
    linear_cka,
    paired_bootstrap_diff,
    predict_fast_ridge,
    predictive_concordance,
    rdm_spearman,
)


def _git_short_head(cwd: Optional[Path] = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd is not None else None,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _load_matrix(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path)
    elif suffix in (".csv", ".tsv"):
        delim = "\t" if suffix == ".tsv" else ","
        arr = np.loadtxt(path, delimiter=delim)
    else:
        raise ValueError(f"Unsupported file format for {path} (expected .npy, .csv, or .tsv)")
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D array in {path}, got shape {arr.shape}")
    return arr


def _normalize_inputs(
    A: np.ndarray,
    B: np.ndarray,
    Y: np.ndarray,
    C: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    A_arr = np.asarray(A, dtype=np.float64)
    B_arr = np.asarray(B, dtype=np.float64)
    Y_arr = np.asarray(Y, dtype=np.float64)
    if A_arr.ndim == 1:
        A_arr = A_arr[:, None]
    if B_arr.ndim == 1:
        B_arr = B_arr[:, None]
    if Y_arr.ndim == 1:
        Y_arr = Y_arr[:, None]
    if A_arr.shape[0] != B_arr.shape[0] or A_arr.shape[0] != Y_arr.shape[0]:
        raise ValueError(
            f"Row count mismatch: A={A_arr.shape}, B={B_arr.shape}, Y={Y_arr.shape}"
        )
    C_arr: Optional[np.ndarray] = None
    if C is not None:
        C_arr = np.asarray(C, dtype=np.float64)
        if C_arr.ndim == 1:
            C_arr = C_arr[:, None]
        if C_arr.shape[0] != A_arr.shape[0]:
            raise ValueError(f"Row count mismatch: C={C_arr.shape}, A={A_arr.shape}")
    return A_arr, B_arr, Y_arr, C_arr


def check_capacity_contract(
    ctor: BaseConstructor,
    Z: np.ndarray,
    expected_n: int,
    expected_c: int,
) -> None:
    """Raise ValueError loudly if a constructor violates exact shape or finiteness."""
    if Z.ndim != 2 or Z.shape != (expected_n, expected_c):
        raise ValueError(
            f"Capacity contract violated by {ctor.name}: expected {(expected_n, expected_c)}, got {Z.shape}"
        )
    if not np.all(np.isfinite(Z)):
        raise ValueError(f"Non-finite values produced by {ctor.name}")


def verify_no_target_leakage(
    ctor_factory,
    A: np.ndarray,
    B: np.ndarray,
    Y: np.ndarray,
    seed: int = 42,
    r2_threshold: float = 0.08,
) -> Dict[str, Any]:
    """Canary verification: shuffling Y must collapse held-out R^2 near zero.

    `ctor_factory` takes `(A_tr, B_tr, Y_tr) -> (Z_tr, Z_te)` on a 70/30 split so
    both honest unsupervised constructors and leaky target-peeking functions can
    be tested identically.
    """
    A_arr, B_arr, Y_arr, _ = _normalize_inputs(A, B, Y)
    n = A_arr.shape[0]
    rng = np.random.default_rng(seed)
    perm_split = rng.permutation(n)
    n_tr = max(2, int(0.7 * n))
    tr_idx, te_idx = perm_split[:n_tr], perm_split[n_tr:]

    Y_shuf = Y_arr[rng.permutation(n)]
    Z_tr, Z_te = ctor_factory(
        A_arr[tr_idx], B_arr[tr_idx], A_arr[te_idx], B_arr[te_idx], Y_shuf[tr_idx], Y_shuf[te_idx]
    )
    out = evaluate_regression_readout(Z_tr, Z_te, Y_shuf[tr_idx], Y_shuf[te_idx])
    shuffled_r2 = float(out["r2"])
    return {
        "passed": bool(shuffled_r2 <= r2_threshold),
        "shuffled_target_r2": shuffled_r2,
        "r2_threshold": float(r2_threshold),
    }


def _rename_model_for_pair(name: str, name_a: str, name_b: str, name_c: str) -> str:
    mapping = {
        "N_only": f"{name_a}_only",
        "M1_only": f"{name_b}_only",
        "Concat_NM1": f"Concat_{name_a}_{name_b}",
        "SecondMachine_M1M2": f"SecondView_{name_b}_{name_c}",
        "Z_Tension_M1M2": f"Z_Tension_{name_b}_{name_c}",
    }
    return mapping.get(name, name)


def audit_pair(
    A: np.ndarray,
    B: np.ndarray,
    Y: np.ndarray,
    C: Optional[np.ndarray] = None,
    capacities: Optional[Sequence[int]] = None,
    n_splits: int = 5,
    seed: int = 42,
    name_a: str = "A",
    name_b: str = "B",
    name_c: str = "C",
) -> Dict[str, Any]:
    """Run the matched-capacity representation audit on any paired `(A, B, Y)` dataset.

    Returns a JSON-serializable receipt containing:
      - `provenance`: commit hash, UTC timestamp, seed, shapes, effective ranks
      - `raw_pair_geometry`: CKA, RDM Spearman, k-NN Jaccard, and bidirectional ridge residuals
      - `models`: per-constructor capacity curves (`r2_curve`, `rdm_curve`, `aucc_r2_mean`, `aucc_r2_std`)
      - `paired_aucc_comparisons`: paired bootstrap diffs (`Z_Tension` minus each control)
      - `checks`: pass/fail diagnostics including shuffled-null separation and collapse flags
    """
    A_arr, B_arr, Y_arr, C_arr = _normalize_inputs(A, B, Y, C)
    n, d_a = A_arr.shape
    d_b = B_arr.shape[1]
    max_cap_allowed = max(2, min(n // 2, max(d_a, d_b)))

    if capacities is None:
        raw_caps = [2, 4, 8, 16, 32]
        caps = [c for c in raw_caps if c <= max_cap_allowed]
        if not caps:
            caps = [max(1, min(2, max_cap_allowed))]
    else:
        caps = sorted({int(c) for c in capacities if 1 <= int(c) <= max_cap_allowed})
        if not caps:
            raise ValueError(f"No valid capacities <= {max_cap_allowed} in {capacities}")

    kf = KFold(n_splits=int(n_splits), shuffle=True, random_state=int(seed))
    splits = list(kf.split(A_arr))
    include_c = C_arr is not None

    # 1. Raw cross-representation geometry & bidirectional residual collapse
    tr0, te0 = splits[0]
    a_to_b = predictive_concordance(A_arr[tr0], A_arr[te0], B_arr[tr0], B_arr[te0])
    b_to_a = predictive_concordance(B_arr[tr0], B_arr[te0], A_arr[tr0], A_arr[te0])

    # Orthogonal residual energy fractions on held-out fold 0
    m_b2a = fit_fast_ridge_loocv(B_arr[tr0], A_arr[tr0])
    m_a2b = fit_fast_ridge_loocv(A_arr[tr0], B_arr[tr0])
    res_a = A_arr[te0] - predict_fast_ridge(B_arr[te0], m_b2a)
    res_b = B_arr[te0] - predict_fast_ridge(A_arr[te0], m_a2b)
    norm_a = max(float(np.linalg.norm(A_arr[te0] - A_arr[te0].mean(axis=0, keepdims=True))), 1e-8)
    norm_b = max(float(np.linalg.norm(B_arr[te0] - B_arr[te0].mean(axis=0, keepdims=True))), 1e-8)

    raw_pair_geometry = {
        "linear_cka": linear_cka(A_arr, B_arr),
        "rdm_spearman": rdm_spearman(A_arr, B_arr),
        "knn15_jaccard": knn_jaccard(A_arr, B_arr, k=min(15, max(1, n - 1))),
        "ridge_r2_A_to_B": a_to_b,
        "ridge_r2_B_to_A": b_to_a,
        "residual_energy_frac_A_given_B": float(np.linalg.norm(res_a) / norm_a),
        "residual_energy_frac_B_given_A": float(np.linalg.norm(res_b) / norm_b),
    }

    # 2. Matched-capacity K-fold audit across all constructors & controls
    max_cap = max(caps)
    template_suite = build_constructor_suite(
        capacity=max_cap, include_m2=include_c, seed=seed, fit_full_blocks=True
    )
    internal_names = [ct.name for ct in template_suite]
    fold_r2: Dict[str, List[List[float]]] = {m: [] for m in internal_names}
    fold_rdm: Dict[str, List[List[float]]] = {m: [] for m in internal_names}
    fold_aucc: Dict[str, List[float]] = {m: [] for m in internal_names}
    fold_eff_rank: Dict[str, List[float]] = {m: [] for m in internal_names}

    for f_idx, (tr_idx, te_idx) in enumerate(splits):
        suite = build_constructor_suite(
            capacity=max_cap,
            include_m2=include_c,
            seed=seed + f_idx,
            fit_full_blocks=True,
        )
        A_tr, A_te = A_arr[tr_idx], A_arr[te_idx]
        B_tr, B_te = B_arr[tr_idx], B_arr[te_idx]
        Y_tr, Y_te = Y_arr[tr_idx], Y_arr[te_idx]
        C_tr = C_arr[tr_idx] if C_arr is not None else None
        C_te = C_arr[te_idx] if C_arr is not None else None

        for ctor in suite:
            Z_tr_full = ctor.fit_transform(A_tr, B_tr, C_tr)
            Z_te_full = ctor.transform(A_te, B_te, C_te)
            r2_curve: List[float] = []
            rdm_curve: List[float] = []
            for c in caps:
                Z_tr = ctor.slice_representation(Z_tr_full, c)
                Z_te = ctor.slice_representation(Z_te_full, c)
                check_capacity_contract(ctor, Z_tr, len(tr_idx), c)
                check_capacity_contract(ctor, Z_te, len(te_idx), c)
                ev = evaluate_regression_readout(Z_tr, Z_te, Y_tr, Y_te)
                r2_curve.append(float(ev["r2"]))
                rdm_curve.append(float(ev["rdm_spearman"]))
                if c == max_cap:
                    fold_eff_rank[ctor.name].append(effective_rank(Z_te))
            fold_r2[ctor.name].append(r2_curve)
            fold_rdm[ctor.name].append(rdm_curve)
            fold_aucc[ctor.name].append(aucc(caps, r2_curve))

    models_out: Dict[str, Any] = {}
    for m in internal_names:
        pub_name = _rename_model_for_pair(m, name_a, name_b, name_c)
        r2_arr = np.asarray(fold_r2[m], dtype=np.float64)
        rdm_arr = np.asarray(fold_rdm[m], dtype=np.float64)
        aucc_arr = np.asarray(fold_aucc[m], dtype=np.float64)
        models_out[pub_name] = {
            "r2_curve": r2_arr.mean(axis=0).tolist(),
            "r2_std_curve": r2_arr.std(axis=0).tolist(),
            "rdm_curve": rdm_arr.mean(axis=0).tolist(),
            "aucc_r2_mean": float(aucc_arr.mean()),
            "aucc_r2_std": float(aucc_arr.std()),
            "effective_rank_at_max_c": float(np.mean(fold_eff_rank[m])),
        }

    # 3. Paired bootstrap comparisons against Z_Tension
    z_scores = fold_aucc["Z_Tension"]
    comparisons: Dict[str, Dict[str, float]] = {}
    for m in internal_names:
        if m == "Z_Tension":
            continue
        pub_name = _rename_model_for_pair(m, name_a, name_b, name_c)
        comparisons[f"Z_Tension_minus_{pub_name}_aucc"] = paired_bootstrap_diff(
            z_scores, fold_aucc[m], n_boot=2000, seed=seed
        )

    # 4. Explicit diagnostic checks (no silent failure)
    z_mean = float(np.mean(z_scores))
    best_single = max(float(np.mean(fold_aucc["N_only"])), float(np.mean(fold_aucc["M1_only"])))
    best_consensus = max(
        float(np.mean(fold_aucc["Consensus_CCA"])),
        float(np.mean(fold_aucc["Consensus_Barycenter"])),
    )
    shuf_mean = float(np.mean(fold_aucc["Z_Tension_Shuffled"]))
    local_gate_mean = float(np.mean(fold_aucc["Z_LocalGate_Null"]))
    second_view_mean = float(np.mean(fold_aucc["SecondMachine_M1M2"])) if include_c else None

    beats_single = z_mean > best_single
    beats_consensus = z_mean > best_consensus
    beats_shuffled = z_mean > shuf_mean
    beats_local_gate = z_mean > local_gate_mean
    beats_second_view = True if second_view_mean is None else (z_mean > second_view_mean)

    # Label-shuffled canary check on Z_Tension itself
    def _z_factory(a_tr, b_tr, a_te, b_te, _y_tr, _y_te):
        ct = build_constructor_suite(capacity=max_cap, include_m2=False, seed=seed)[-1]
        return ct.fit_transform(a_tr, b_tr), ct.transform(a_te, b_te)

    leakage_canary = verify_no_target_leakage(_z_factory, A_arr, B_arr, Y_arr, seed=seed + 77)

    if not leakage_canary["passed"]:
        verdict = "FAIL_LEAKAGE_CANARY"
    elif beats_single and beats_consensus and beats_shuffled and beats_local_gate and beats_second_view:
        verdict = "TENSION_SURVIVES_ALL_CONTROLS"
    elif beats_shuffled and not beats_consensus:
        verdict = "CONSENSUS_OR_NULL_SUFFICIENT"
    elif second_view_mean is not None and not beats_second_view:
        verdict = "SECOND_VIEW_CONFOUND"
    else:
        verdict = "NO_TENSION_ADVANTAGE"

    checks = {
        "capacity_contract_verified": True,
        "leakage_canary": leakage_canary,
        "z_tension_beats_single_views": beats_single,
        "z_tension_beats_consensus": beats_consensus,
        "z_tension_beats_shuffled_null": beats_shuffled,
        "z_tension_beats_local_gate_null": beats_local_gate,
        "z_tension_beats_second_view_control": beats_second_view if include_c else None,
        "z_tension_effective_rank_ratio": float(
            np.mean(fold_eff_rank["Z_Tension"]) / max(1, max_cap)
        ),
        "summary_verdict": verdict,
    }

    return {
        "provenance": {
            "git_commit": _git_short_head(Path(__file__).resolve().parents[1]),
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seed": int(seed),
            "n_samples": int(n),
            "n_splits": int(n_splits),
            "capacities": list(caps),
            "shapes": {
                name_a: list(A_arr.shape),
                name_b: list(B_arr.shape),
                "Y": list(Y_arr.shape),
                **({name_c: list(C_arr.shape)} if C_arr is not None else {}),
            },
            "effective_ranks": {
                name_a: effective_rank(A_arr),
                name_b: effective_rank(B_arr),
                **({name_c: effective_rank(C_arr)} if C_arr is not None else {}),
            },
        },
        "raw_pair_geometry": raw_pair_geometry,
        "models": models_out,
        "paired_aucc_comparisons": comparisons,
        "checks": checks,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run Genesis matched-capacity representation audit on any paired (A, B, Y) matrices."
    )
    parser.add_argument("--a", required=True, type=Path, help="Path to view A matrix (.npy/.csv/.tsv)")
    parser.add_argument("--b", required=True, type=Path, help="Path to view B matrix (.npy/.csv/.tsv)")
    parser.add_argument("--y", required=True, type=Path, help="Path to target vector/matrix (.npy/.csv/.tsv)")
    parser.add_argument("--c", default=None, type=Path, help="Optional third-view control matrix (.npy/.csv/.tsv)")
    parser.add_argument("--name-a", default="A", help="Label for view A")
    parser.add_argument("--name-b", default="B", help="Label for view B")
    parser.add_argument("--name-c", default="C", help="Label for optional view C")
    parser.add_argument(
        "--capacities",
        default="2,4,8,16,32",
        help="Comma-separated bounded interface capacities (default: 2,4,8,16,32)",
    )
    parser.add_argument("--splits", type=int, default=5, help="Number of K-fold CV splits (default: 5)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--out", default=None, type=Path, help="Optional output JSON receipt path")
    args = parser.parse_args(argv)

    A = _load_matrix(args.a)
    B = _load_matrix(args.b)
    Y = _load_matrix(args.y)
    C = _load_matrix(args.c) if args.c is not None else None
    caps = [int(tok.strip()) for tok in args.capacities.split(",") if tok.strip()]

    report = audit_pair(
        A,
        B,
        Y,
        C=C,
        capacities=caps,
        n_splits=args.splits,
        seed=args.seed,
        name_a=args.name_a,
        name_b=args.name_b,
        name_c=args.name_c,
    )
    text = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"Wrote audit receipt to {args.out} (verdict={report['checks']['summary_verdict']})")
    else:
        print(text)


if __name__ == "__main__":
    main()
