"""Known-truth synthetic calibration worlds for bounded-capacity joint probes."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .constructors import build_constructor_suite
from .metrics import (
    aucc,
    evaluate_graded_concordance,
    evaluate_regression_readout,
    paired_bootstrap_diff,
)


CAPACITIES = [2, 4, 8, 16, 32, 64]
REGIME_NAMES = [
    "regime_a_consensus_sufficient_null",
    "regime_b_bio_tension_critical",
    "regime_c_disagreement_interaction",
    "regime_d_second_machine_confound_null",
]


def _orthonormal_proj(d_in: int, d_out: int, rng: np.random.Generator) -> np.ndarray:
    A = rng.normal(0.0, 1.0, size=(d_in, d_out))
    Q, _ = np.linalg.qr(A.T)
    return Q.T  # shape (d_in, d_out), orthonormal rows if d_in <= d_out


def generate_orc2_regime(
    regime: str,
    n_train: int = 600,
    n_test: int = 300,
    d_view: int = 96,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Generate `(N, M1, M2, Y)` train/test splits for one of 4 synthetic calibration regimes."""
    rng = np.random.default_rng(seed)
    n = n_train + n_test

    # Shared low-dim signal S and orthogonal nuisance banks
    S = rng.normal(0.0, 1.0, size=(n, 4))
    U_N = rng.normal(0.0, 1.0, size=(n, 4))
    U_M1 = rng.normal(0.0, 1.0, size=(n, 4))
    U_M2 = rng.normal(0.0, 1.0, size=(n, 4))
    D_N = rng.normal(0.0, 1.0, size=(n, 20))
    D_M1 = rng.normal(0.0, 1.0, size=(n, 20))
    D_M2 = rng.normal(0.0, 1.0, size=(n, 20))
    Delta = rng.normal(0.0, 1.0, size=(n, 4))

    P_S_N = _orthonormal_proj(4, d_view, rng)
    P_U_N = _orthonormal_proj(4, d_view, rng)
    P_D_N = _orthonormal_proj(20, d_view, rng)

    P_S_M1 = _orthonormal_proj(4, d_view, rng)
    P_U_M1 = _orthonormal_proj(4, d_view, rng)
    P_D_M1 = _orthonormal_proj(20, d_view, rng)

    P_S_M2 = _orthonormal_proj(4, d_view, rng)
    P_U_M2 = _orthonormal_proj(4, d_view, rng)
    P_D_M2 = _orthonormal_proj(20, d_view, rng)

    Wy_shared = rng.normal(0.0, 1.0, size=(4, 8))
    Wy_extra = rng.normal(0.0, 1.0, size=(4, 8))

    if regime == "regime_a_consensus_sufficient_null":
        # Shared S drives Y; private + high-variance nuisance components are distractors.
        N = 1.5 * (S @ P_S_N) + 2.5 * (D_N @ P_D_N) + rng.normal(0.0, 0.2, size=(n, d_view))
        M1 = 1.5 * (S @ P_S_M1) + 2.5 * (D_M1 @ P_D_M1) + rng.normal(0.0, 0.2, size=(n, d_view))
        M2 = 1.5 * (S @ P_S_M2) + 2.5 * (D_M2 @ P_D_M2) + rng.normal(0.0, 0.2, size=(n, d_view))
        Y = S @ Wy_shared + rng.normal(0.0, 0.2, size=(n, 8))

    elif regime == "regime_b_bio_tension_critical":
        # Both shared S and biological-unique U_N drive Y.
        # M1/M2 see clean S plus strong orthogonal machine confounders D_M1/D_M2.
        # N sees noisier S + coherent biological U_N + moderate nuisance D_N.
        N = (
            1.1 * (S @ P_S_N)
            + 2.2 * (U_N @ P_U_N)
            + 0.85 * (D_N @ P_D_N)
            + rng.normal(0.0, 0.25, size=(n, d_view))
        )
        M1 = (
            2.2 * (S @ P_S_M1)
            + 2.8 * (D_M1 @ P_D_M1)
            + rng.normal(0.0, 0.15, size=(n, d_view))
        )
        M2 = (
            2.0 * (S @ P_S_M2)
            + 2.4 * (D_M2 @ P_D_M2)
            + rng.normal(0.0, 0.15, size=(n, d_view))
        )
        Y = 1.2 * (S @ Wy_shared) + 1.4 * (U_N @ Wy_extra) + rng.normal(0.0, 0.15, size=(n, 8))

    elif regime == "regime_c_disagreement_interaction":
        # Aligned subspace has two blocks: S (consensus) and A +/- Delta (structured disagreement).
        # Averaging N and M1 cancels Delta; moderate distractors still confound naive views.
        A = rng.normal(0.0, 1.0, size=(n, 4))
        P_A_N = _orthonormal_proj(4, d_view, rng)
        P_A_M1 = _orthonormal_proj(4, d_view, rng)
        N = (
            1.5 * (S @ P_S_N)
            + 1.6 * ((A + 0.85 * Delta) @ P_A_N)
            + 1.1 * (D_N @ P_D_N)
            + rng.normal(0.0, 0.15, size=(n, d_view))
        )
        M1 = (
            1.5 * (S @ P_S_M1)
            + 1.6 * ((A - 0.85 * Delta) @ P_A_M1)
            + 1.1 * (D_M1 @ P_D_M1)
            + rng.normal(0.0, 0.15, size=(n, d_view))
        )
        M2 = (
            1.5 * (S @ P_S_M2)
            + 1.1 * (D_M2 @ P_D_M2)
            + rng.normal(0.0, 0.15, size=(n, d_view))
        )
        Y = (S @ Wy_shared) + 1.6 * (Delta @ Wy_extra) + rng.normal(0.0, 0.15, size=(n, 8))

    elif regime == "regime_d_second_machine_confound_null":
        # M1 + M2 carry both visual factors (S and U_M2) driving Y;
        # N sees only a noisy subset S + nuisance D_N (zero unique biological signal for Y).
        N = 1.2 * (S @ P_S_N) + 2.2 * (D_N @ P_D_N) + rng.normal(0.0, 0.35, size=(n, d_view))
        M1 = 1.8 * (S @ P_S_M1) + 1.6 * (U_M1 @ P_U_M1) + 0.8 * (D_M1 @ P_D_M1) + rng.normal(0.0, 0.15, size=(n, d_view))
        M2 = 1.6 * (S @ P_S_M2) + 2.0 * (U_M2 @ P_U_M2) + 0.8 * (D_M2 @ P_D_M2) + rng.normal(0.0, 0.15, size=(n, d_view))
        Y = (S @ Wy_shared) + 1.4 * (U_M2 @ Wy_extra) + rng.normal(0.0, 0.15, size=(n, 8))

    else:
        raise ValueError(f"Unknown ORC-2 regime: {regime}")

    return {
        "N_tr": N[:n_train],
        "N_te": N[n_train:],
        "M1_tr": M1[:n_train],
        "M1_te": M1[n_train:],
        "M2_tr": M2[:n_train],
        "M2_te": M2[n_train:],
        "Y_tr": Y[:n_train],
        "Y_te": Y[n_train:],
    }


def run_orc2_suite(
    capacities: List[int] = CAPACITIES,
    seeds: List[int] = (101, 102, 103, 104, 105),
) -> Dict:
    """Run all 4 synthetic calibration regimes across seeds and bounded capacities."""
    report: Dict = {"capacities": list(capacities), "seeds": list(seeds), "regimes": {}}

    mid_c = capacities[len(capacities) // 2]
    max_c = max(capacities)
    for regime in REGIME_NAMES:
        per_model_by_c: Dict[str, Dict[int, List[Dict[str, float]]]] = {}
        for seed in seeds:
            data = generate_orc2_regime(regime, seed=seed)
            suite = build_constructor_suite(
                capacity=max_c, include_m2=True, seed=seed, fit_full_blocks=True
            )
            for ctor in suite:
                Z_tr_full = ctor.fit_transform(data["N_tr"], data["M1_tr"], data["M2_tr"])
                Z_te_full = ctor.transform(data["N_te"], data["M1_te"], data["M2_te"])
                for c in capacities:
                    Z_tr = ctor.slice_representation(Z_tr_full, c)
                    Z_te = ctor.slice_representation(Z_te_full, c)
                    if c == mid_c:
                        metrics = evaluate_graded_concordance(
                            Z_tr,
                            Z_te,
                            data["N_tr"],
                            data["N_te"],
                            data["M1_tr"],
                            data["M1_te"],
                            data["Y_tr"],
                            data["Y_te"],
                        )
                    else:
                        reg_out = evaluate_regression_readout(
                            Z_tr, Z_te, data["Y_tr"], data["Y_te"]
                        )
                        metrics = {
                            "func_r2": reg_out["r2"],
                            "func_pearson_r": reg_out["pearson_r"],
                            "func_rdm_spearman": reg_out["rdm_spearman"],
                        }
                    per_model_by_c.setdefault(ctor.name, {}).setdefault(c, []).append(metrics)

        summary: Dict[str, Dict] = {}
        aucc_per_seed: Dict[str, List[float]] = {}
        for model_name, by_c in per_model_by_c.items():
            r2_curve = [float(np.mean([m["func_r2"] for m in by_c[c]])) for c in capacities]
            r2_std_curve = [float(np.std([m["func_r2"] for m in by_c[c]])) for c in capacities]
            rdm_curve = [float(np.mean([m["func_rdm_spearman"] for m in by_c[c]])) for c in capacities]

            seed_auccs = []
            for s_idx in range(len(seeds)):
                s_scores = [by_c[c][s_idx]["func_r2"] for c in capacities]
                seed_auccs.append(aucc(capacities, s_scores))
            aucc_per_seed[model_name] = seed_auccs

            mid_c = capacities[len(capacities) // 2]
            mid_metrics = by_c[mid_c]
            summary[model_name] = {
                "r2_curve": r2_curve,
                "r2_std_curve": r2_std_curve,
                "rdm_curve": rdm_curve,
                "aucc_mean": float(np.mean(seed_auccs)),
                "aucc_std": float(np.std(seed_auccs)),
                "best_r2": float(max(r2_curve)),
                f"c{mid_c}_rel_cka_N": float(np.mean([m["rel_cka_N"] for m in mid_metrics])),
                f"c{mid_c}_rel_cka_M1": float(np.mean([m["rel_cka_M1"] for m in mid_metrics])),
                f"c{mid_c}_pred_conc_N": float(np.mean([m["pred_conc_N"] for m in mid_metrics])),
                f"c{mid_c}_pred_conc_M1": float(np.mean([m["pred_conc_M1"] for m in mid_metrics])),
            }

        # Pre-registered paired comparisons against Z_Tension
        comparisons = {}
        zt_auccs = aucc_per_seed["Z_Tension"]
        for ctrl in [
            "N_only",
            "M1_only",
            "Consensus_CCA",
            "Consensus_Barycenter",
            "Concat_NM1",
            "SecondMachine_M1M2",
            "Z_Tension_M1M2",
            "Z_G_only",
            "Z_Tension_Shuffled",
            "Z_LocalGate_Null",
        ]:
            comparisons[f"Z_Tension_minus_{ctrl}_aucc"] = paired_bootstrap_diff(
                zt_auccs, aucc_per_seed[ctrl], seed=42
            )

        report["regimes"][regime] = {
            "models": summary,
            "paired_aucc_comparisons": comparisons,
        }

    return report


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = run_orc2_suite()
    out_path = out_dir / "track1_orc2_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Saved synthetic calibration results to {out_path}")
    for regime, rdata in report["regimes"].items():
        print(f"\n=== {regime} ===")
        print(f"{'Constructor':22s} | {'AUCC(R2)':>10s} | {'Best R2':>8s} | Curve {report['capacities']}")
        print("-" * 92)
        for name, m in rdata["models"].items():
            curve_str = ", ".join(f"{v:+.3f}" for v in m["r2_curve"])
            print(f"{name:22s} | {m['aucc_mean']:+10.4f} | {m['best_r2']:+8.4f} | [{curve_str}]")


if __name__ == "__main__":
    main()
