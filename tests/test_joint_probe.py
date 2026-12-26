"""Unit, calibration, and canary failure-verification tests for genesis_core.joint_probe."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from genesis_core.joint_probe.audit_pair import (
    audit_pair,
    check_capacity_contract,
    main as audit_pair_main,
    verify_no_target_leakage,
)
from genesis_core.joint_probe.audit_triad import audit_triad
from genesis_core.joint_probe.constructors import (
    AdaptiveTensionConstructor,
    SingleViewConstructor,
    TensionSubstrateConstructor,
    build_constructor_suite,
)
from genesis_core.joint_probe.metrics import (
    evaluate_regression_readout,
    knn_jaccard,
    linear_cka,
    rdm_spearman,
    triplet_odd_one_out_accuracy,
)
from genesis_core.joint_probe.synthetic import generate_orc2_regime, run_orc2_suite


class JointProbeTests(unittest.TestCase):
    def test_constructor_shapes_and_zero_target_leakage(self):
        data = generate_orc2_regime(
            "regime_b_bio_tension_critical", n_train=120, n_test=60, d_view=48, seed=7
        )
        for c in (2, 8, 16):
            suite = build_constructor_suite(capacity=c, include_m2=True, seed=11)
            for ctor in suite:
                Z_tr_1 = ctor.fit_transform(data["N_tr"], data["M1_tr"], data["M2_tr"])
                Z_te_1 = ctor.transform(data["N_te"], data["M1_te"], data["M2_te"])
                self.assertEqual(Z_tr_1.shape, (120, c))
                self.assertEqual(Z_te_1.shape, (60, c))
                self.assertTrue(np.all(np.isfinite(Z_tr_1)) and np.all(np.isfinite(Z_te_1)))

            z1 = TensionSubstrateConstructor(capacity=c, seed=11)
            z2 = TensionSubstrateConstructor(capacity=c, seed=11)
            a_tr = z1.fit_transform(data["N_tr"], data["M1_tr"])
            b_tr = z2.fit_transform(data["N_tr"], data["M1_tr"])
            np.testing.assert_allclose(a_tr, b_tr, atol=1e-12)

    def test_metrics_identities_and_triplet_accuracy(self):
        rng = np.random.default_rng(0)
        X = rng.normal(0.0, 1.0, size=(50, 12))
        self.assertLess(abs(linear_cka(X, X) - 1.0), 1e-9)
        self.assertLess(abs(rdm_spearman(X, X) - 1.0), 1e-9)
        self.assertLess(abs(knn_jaccard(X, X, k=10) - 1.0), 1e-9)

        emb = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        acc, per = triplet_odd_one_out_accuracy(emb, np.array([[0, 1, 2]]), similarity="dot")
        self.assertEqual(acc, 1.0)
        self.assertEqual(per[0], 1.0)

    def test_canary_label_shuffle_collapses_all_constructors(self):
        data = generate_orc2_regime(
            "regime_c_disagreement_interaction", n_train=140, n_test=80, d_view=48, seed=19
        )
        rng = np.random.default_rng(123)
        Y_tr_shuf = data["Y_tr"][rng.permutation(len(data["Y_tr"]))]
        Y_te_shuf = data["Y_te"][rng.permutation(len(data["Y_te"]))]

        suite = build_constructor_suite(capacity=16, include_m2=True, seed=19)
        for ctor in suite:
            Z_tr = ctor.fit_transform(data["N_tr"], data["M1_tr"], data["M2_tr"])
            Z_te = ctor.transform(data["N_te"], data["M1_te"], data["M2_te"])
            ev = evaluate_regression_readout(Z_tr, Z_te, Y_tr_shuf, Y_te_shuf)
            self.assertLess(ev["r2"], 0.05)

    def test_canary_leakage_detector_catches_injected_target_leak(self):
        data = generate_orc2_regime(
            "regime_c_disagreement_interaction", n_train=150, n_test=50, d_view=48, seed=29
        )
        A = np.vstack([data["N_tr"], data["N_te"]])
        B = np.vstack([data["M1_tr"], data["M1_te"]])
        Y = np.vstack([data["Y_tr"], data["Y_te"]])

        def honest_factory(a_tr, b_tr, a_te, b_te, _y_tr, _y_te):
            ct = TensionSubstrateConstructor(capacity=16, seed=29)
            return ct.fit_transform(a_tr, b_tr), ct.transform(a_te, b_te)

        def leaky_factory(a_tr, b_tr, a_te, b_te, y_tr, y_te):
            return y_tr, y_te

        honest_res = verify_no_target_leakage(honest_factory, A, B, Y, seed=29)
        leaky_res = verify_no_target_leakage(leaky_factory, A, B, Y, seed=29)
        self.assertTrue(honest_res["passed"])
        self.assertFalse(leaky_res["passed"])
        self.assertGreater(leaky_res["shuffled_target_r2"], 0.90)

    def test_canary_capacity_contract_rejects_over_capacity_and_nans(self):
        ctor = SingleViewConstructor(capacity=8, which="N", seed=5)
        with self.assertRaisesRegex(ValueError, "Capacity contract violated"):
            check_capacity_contract(ctor, np.zeros((20, 9)), expected_n=20, expected_c=8)
        bad = np.zeros((20, 8))
        bad[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            check_capacity_contract(ctor, bad, expected_n=20, expected_c=8)

    def test_audit_pair_api_and_cli_receipt(self):
        reg_a = generate_orc2_regime(
            "regime_a_consensus_sufficient_null", n_train=160, n_test=40, d_view=40, seed=31
        )
        rep_a = audit_pair(
            np.vstack([reg_a["N_tr"], reg_a["N_te"]]),
            np.vstack([reg_a["M1_tr"], reg_a["M1_te"]]),
            np.vstack([reg_a["Y_tr"], reg_a["Y_te"]]),
            capacities=[4, 8, 16],
            n_splits=3,
            seed=31,
            name_a="FamilyA",
            name_b="FamilyB",
        )
        self.assertTrue(rep_a["checks"]["leakage_canary"]["passed"])
        self.assertEqual(rep_a["checks"]["summary_verdict"], "CONSENSUS_OR_NULL_SUFFICIENT")
        self.assertIn("FamilyA_only", rep_a["models"])
        self.assertIn("FamilyB_only", rep_a["models"])

        reg_c = generate_orc2_regime(
            "regime_c_disagreement_interaction", n_train=160, n_test=40, d_view=40, seed=37
        )
        A_c = np.vstack([reg_c["N_tr"], reg_c["N_te"]])
        B_c = np.vstack([reg_c["M1_tr"], reg_c["M1_te"]])
        Y_c = np.vstack([reg_c["Y_tr"], reg_c["Y_te"]])
        C_c = np.vstack([reg_c["M2_tr"], reg_c["M2_te"]])

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            pa, pb, py, pc = tmp_path / "a.npy", tmp_path / "b.npy", tmp_path / "y.npy", tmp_path / "c.npy"
            pout = tmp_path / "receipt.json"
            np.save(pa, A_c)
            np.save(pb, B_c)
            np.save(py, Y_c)
            np.save(pc, C_c)

            audit_pair_main(
                [
                    "--a", str(pa),
                    "--b", str(pb),
                    "--y", str(py),
                    "--c", str(pc),
                    "--capacities", "4,8,16",
                    "--splits", "3",
                    "--seed", "37",
                    "--out", str(pout),
                ]
            )
            receipt = json.loads(pout.read_text(encoding="utf-8"))
            self.assertEqual(receipt["provenance"]["seed"], 37)
            self.assertNotEqual(receipt["provenance"]["git_commit"], "")
            self.assertTrue(receipt["checks"]["leakage_canary"]["passed"])
            self.assertEqual(receipt["checks"]["summary_verdict"], "TENSION_SURVIVES_ALL_CONTROLS")

    def test_gated_tension_rejects_uncoupled_noise_and_keeps_disagreement_win(self):
        rng = np.random.default_rng(101)
        n = 180
        # Purely uncoupled noise view B alongside structured A => w_res_b should collapse to ~0
        z_lat = rng.normal(size=(n, 6))
        A = z_lat @ rng.normal(size=(6, 16)) + 0.1 * rng.normal(size=(n, 16))
        B_noise = rng.normal(size=(n, 20))
        ct_noise = TensionSubstrateConstructor(
            capacity=8, variant="gated", pair="NM1", seed=101, fit_full_blocks=True
        )
        Z_tr = ct_noise.slice_representation(ct_noise.fit_transform(A[:120], B_noise[:120]), 8)
        Z_te = ct_noise.slice_representation(ct_noise.transform(A[120:], B_noise[120:]), 8)
        check_capacity_contract(ct_noise, Z_tr, 120, 8)
        check_capacity_contract(ct_noise, Z_te, 60, 8)
        assert ct_noise.gate_diagnostics_ is not None
        self.assertLess(ct_noise.gate_diagnostics_["w_res_b"], 0.05)
        self.assertLess(ct_noise.gate_diagnostics_["w_res_a"], 0.05)
        self.assertLess(ct_noise.gate_diagnostics_["mean_c_oof_top4"], 0.15)

        # Determinism & label-shuffle canary on regime_c_disagreement_interaction
        reg_c = generate_orc2_regime(
            "regime_c_disagreement_interaction", n_train=160, n_test=80, d_view=40, seed=41
        )
        g1 = TensionSubstrateConstructor(capacity=16, variant="gated", seed=41, fit_full_blocks=True)
        g2 = TensionSubstrateConstructor(capacity=16, variant="gated", seed=41, fit_full_blocks=True)
        tr1 = g1.slice_representation(g1.fit_transform(reg_c["N_tr"], reg_c["M1_tr"]), 16)
        tr2 = g2.slice_representation(g2.fit_transform(reg_c["N_tr"], reg_c["M1_tr"]), 16)
        np.testing.assert_allclose(tr1, tr2, atol=1e-12)

        te1 = g1.slice_representation(g1.transform(reg_c["N_te"], reg_c["M1_te"]), 16)
        ev_g = evaluate_regression_readout(tr1, te1, reg_c["Y_tr"], reg_c["Y_te"])
        cca = build_constructor_suite(capacity=16, include_m2=False, seed=41)[2]
        ev_c = evaluate_regression_readout(
            cca.fit_transform(reg_c["N_tr"], reg_c["M1_tr"]),
            cca.transform(reg_c["N_te"], reg_c["M1_te"]),
            reg_c["Y_tr"],
            reg_c["Y_te"],
        )
        self.assertGreater(ev_g["r2"], ev_c["r2"])

        A_c = np.vstack([reg_c["N_tr"], reg_c["N_te"]])
        B_c = np.vstack([reg_c["M1_tr"], reg_c["M1_te"]])
        Y_c = np.vstack([reg_c["Y_tr"], reg_c["Y_te"]])

        def _gated_factory(a_tr, b_tr, a_te, b_te, _y_tr, _y_te):
            ct = TensionSubstrateConstructor(capacity=16, variant="gated", seed=41, fit_full_blocks=True)
            return (
                ct.slice_representation(ct.fit_transform(a_tr, b_tr), 16),
                ct.slice_representation(ct.transform(a_te, b_te), 16),
            )

        canary = verify_no_target_leakage(_gated_factory, A_c, B_c, Y_c, seed=41)
        self.assertTrue(canary["passed"])

    def test_audit_triad_body_mediation_and_oof_hook(self):
        rng = np.random.default_rng(77)
        n = 150
        # A and M share a strong factor entirely mediated by B
        B = rng.normal(size=(n, 10))
        A = B @ rng.normal(size=(10, 14)) + 0.25 * rng.normal(size=(n, 14))
        M = B @ rng.normal(size=(10, 12)) + 0.25 * rng.normal(size=(n, 12))
        Y = B[:, :2] + 0.1 * rng.normal(size=(n, 2))

        rep = audit_triad(
            A, B, M, Y, capacities=[4, 8], n_splits=3, seed=77, name_a="Brain", name_b="Body", name_m="Model"
        )
        self.assertTrue(rep["leakage_canary"]["passed"])
        raw_cka = rep["pairwise_geometry"]["Brain_Model"]["linear_cka"]
        res_cka = rep["body_conditioned_concordance"]["residual_linear_cka"]
        self.assertGreater(raw_cka, 0.4)
        self.assertLess(res_cka, raw_cka * 0.35)
        self.assertGreater(rep["body_conditioned_concordance"]["body_mediated_cka_frac"], 0.65)
        self.assertIn("Z_Tension_Gated_BrainPlusBody_Model", rep["models"])
        self.assertIn("Z_Adaptive_Brain_Model", rep["models"])
        self.assertIn("Z_Adaptive_BrainPlusBody_Model", rep["models"])
        self.assertIn("adaptive_diagnostics", rep)
        self.assertIn("Z_Adaptive_Brain_Model", rep["adaptive_diagnostics"])

        # Verify fold_model_fn OOF hook
        def _oof_fn(tr_idx, te_idx, fold_idx):
            return M[tr_idx], M[te_idx], {"train_dyn_r2": 0.8, "test_dyn_r2": 0.7}

        rep_oof = audit_triad(
            A, B, None, Y, capacities=[4, 8], n_splits=3, seed=77, fold_model_fn=_oof_fn
        )
        self.assertTrue(rep_oof["provenance"]["oof_model_provided"])
        self.assertTrue(rep_oof["leakage_canary"]["passed"])
        self.assertAlmostEqual(rep_oof["model_training_summary"]["mean"]["test_dyn_r2"], 0.7, places=12)

    def test_adaptive_tension_orthogonality_hubness_and_regimes(self):
        # 1. Capacity contract & determinism across c in (4, 8, 16)
        data = generate_orc2_regime(
            "regime_c_disagreement_interaction", n_train=160, n_test=80, d_view=48, seed=53
        )
        for c in (4, 8, 16):
            a1 = AdaptiveTensionConstructor(capacity=c, seed=53, fit_full_blocks=True)
            a2 = AdaptiveTensionConstructor(capacity=c, seed=53, fit_full_blocks=True)
            z1_f = a1.fit_transform(data["N_tr"], data["M1_tr"])
            z2_f = a2.fit_transform(data["N_tr"], data["M1_tr"])
            z1_tr = a1.slice_representation(z1_f, c)
            z1_te = a1.slice_representation(a1.transform(data["N_te"], data["M1_te"]), c)
            check_capacity_contract(a1, z1_tr, len(data["N_tr"]), c)
            check_capacity_contract(a1, z1_te, len(data["N_te"]), c)
            np.testing.assert_allclose(z1_f, z2_f, atol=1e-12)

        # 2. Train-set orthogonality between G_orth and T_tr
        cap = 16
        ctor = AdaptiveTensionConstructor(capacity=cap, seed=53, fit_full_blocks=True)
        Z_tr_full = ctor.fit_transform(data["N_tr"], data["M1_tr"])
        k_orth = min(8, cap)
        G_orth = Z_tr_full[:, :k_orth]
        T_tr = Z_tr_full[:, cap:]
        Gc = G_orth - G_orth.mean(axis=0, keepdims=True)
        Tc = T_tr - T_tr.mean(axis=0, keepdims=True)
        orth_ratio = float(
            np.linalg.norm(Gc.T @ Tc, ord="fro")
            / max(float(np.linalg.norm(Gc, ord="fro") * np.linalg.norm(Tc, ord="fro")), 1e-12)
        )
        self.assertLess(orth_ratio, 0.05)

        # 3. Spectral RSA hubness flag: heavy-tailed radial-norm view vs isotropic Gaussian
        rng = np.random.default_rng(61)
        A_hub = rng.normal(size=(120, 24)) * np.exp(rng.normal(0.0, 1.5, size=(120, 1)))
        B_gauss = rng.normal(size=(120, 24))
        c_hub = AdaptiveTensionConstructor(capacity=8, seed=61, fit_full_blocks=True)
        c_hub.fit(A_hub, B_gauss)
        assert c_hub.adaptive_diagnostics_ is not None
        self.assertEqual(c_hub.adaptive_diagnostics_["high_hubness_a"], 1.0)
        self.assertGreater(c_hub.adaptive_diagnostics_["eta_euc_a"], 0.70)
        self.assertEqual(c_hub.adaptive_diagnostics_["high_hubness_b"], 0.0)

        # 4. Regime A: beats rigid Z_Tension on AUCC across [4, 8, 16] with frac_g > 0.60
        caps = [4, 8, 16]
        reg_a = generate_orc2_regime(
            "regime_a_consensus_sufficient_null", n_train=300, n_test=150, d_view=64, seed=71
        )
        za_a = AdaptiveTensionConstructor(capacity=16, seed=71, fit_full_blocks=True)
        zt_a = TensionSubstrateConstructor(capacity=16, variant="full", pair="NM1", seed=71, fit_full_blocks=True)
        za_a_tr = za_a.fit_transform(reg_a["N_tr"], reg_a["M1_tr"])
        za_a_te = za_a.transform(reg_a["N_te"], reg_a["M1_te"])
        zt_a_tr = zt_a.fit_transform(reg_a["N_tr"], reg_a["M1_tr"])
        zt_a_te = zt_a.transform(reg_a["N_te"], reg_a["M1_te"])
        curve_za_a = [
            float(evaluate_regression_readout(za_a.slice_representation(za_a_tr, c), za_a.slice_representation(za_a_te, c), reg_a["Y_tr"], reg_a["Y_te"])["r2"])
            for c in caps
        ]
        curve_zt_a = [
            float(evaluate_regression_readout(zt_a.slice_representation(zt_a_tr, c), zt_a.slice_representation(zt_a_te, c), reg_a["Y_tr"], reg_a["Y_te"])["r2"])
            for c in caps
        ]
        aucc_za_a = float(np.trapezoid(curve_za_a, np.log2(caps)) / (np.log2(caps[-1]) - np.log2(caps[0])))
        aucc_zt_a = float(np.trapezoid(curve_zt_a, np.log2(caps)) / (np.log2(caps[-1]) - np.log2(caps[0])))
        assert za_a.adaptive_diagnostics_ is not None
        self.assertGreater(za_a.adaptive_diagnostics_["frac_g"], 0.60)
        self.assertGreater(aucc_za_a, aucc_zt_a)

        # 5. Regime C: beats Consensus_CCA by > 0.15 on R2@16
        reg_c = generate_orc2_regime(
            "regime_c_disagreement_interaction", n_train=300, n_test=150, d_view=64, seed=73
        )
        za_c = AdaptiveTensionConstructor(capacity=16, seed=73, fit_full_blocks=True)
        cca_c = build_constructor_suite(capacity=16, include_m2=False, seed=73)[2]
        ev_za_c = evaluate_regression_readout(
            za_c.slice_representation(za_c.fit_transform(reg_c["N_tr"], reg_c["M1_tr"]), 16),
            za_c.slice_representation(za_c.transform(reg_c["N_te"], reg_c["M1_te"]), 16),
            reg_c["Y_tr"],
            reg_c["Y_te"],
        )
        ev_cca_c = evaluate_regression_readout(
            cca_c.fit_transform(reg_c["N_tr"], reg_c["M1_tr"]),
            cca_c.transform(reg_c["N_te"], reg_c["M1_te"]),
            reg_c["Y_tr"],
            reg_c["Y_te"],
        )
        self.assertGreater(ev_za_c["r2"] - ev_cca_c["r2"], 0.15)

        # 6. Zero target leakage canary
        A_c = np.vstack([reg_c["N_tr"], reg_c["N_te"]])
        B_c = np.vstack([reg_c["M1_tr"], reg_c["M1_te"]])
        Y_c = np.vstack([reg_c["Y_tr"], reg_c["Y_te"]])

        def _adap_factory(a_tr, b_tr, a_te, b_te, _y_tr, _y_te):
            ct = AdaptiveTensionConstructor(capacity=16, seed=73, fit_full_blocks=True)
            return (
                ct.slice_representation(ct.fit_transform(a_tr, b_tr), 16),
                ct.slice_representation(ct.transform(a_te, b_te), 16),
            )

        canary = verify_no_target_leakage(_adap_factory, A_c, B_c, Y_c, seed=73)
        self.assertTrue(canary["passed"])

    def test_synthetic_four_calibration_regimes(self):
        report = run_orc2_suite(capacities=[4, 8, 16, 32], seeds=(201, 202))
        regimes = report["regimes"]

        ra = regimes["regime_a_consensus_sufficient_null"]["models"]
        self.assertGreaterEqual(ra["Consensus_CCA"]["aucc_mean"], ra["Z_Tension"]["aucc_mean"] - 0.03)
        self.assertGreater(ra["Consensus_CCA"]["best_r2"], 0.70)

        rb = regimes["regime_b_bio_tension_critical"]["models"]
        self.assertGreater(rb["Z_Tension"]["aucc_mean"], rb["Consensus_CCA"]["aucc_mean"] + 0.05)
        self.assertGreater(rb["Z_Tension"]["aucc_mean"], rb["Consensus_Barycenter"]["aucc_mean"] + 0.025)
        self.assertGreater(rb["Z_Tension"]["aucc_mean"], rb["M1_only"]["aucc_mean"] + 0.05)
        self.assertGreater(rb["Z_Tension"]["aucc_mean"], rb["SecondMachine_M1M2"]["aucc_mean"] + 0.05)
        self.assertGreater(rb["Z_Tension"]["aucc_mean"], rb["Z_G_only"]["aucc_mean"] + 0.05)
        self.assertGreater(rb["Z_Tension"]["aucc_mean"], rb["Z_Tension_Shuffled"]["aucc_mean"] + 0.05)

        rc = regimes["regime_c_disagreement_interaction"]["models"]
        self.assertGreater(rc["Z_Tension"]["aucc_mean"], rc["Consensus_CCA"]["aucc_mean"] + 0.05)
        self.assertGreater(rc["Z_Tension"]["aucc_mean"], rc["Consensus_Barycenter"]["aucc_mean"] + 0.05)
        self.assertGreater(rc["Z_Tension"]["aucc_mean"], rc["Z_G_only"]["aucc_mean"] + 0.05)
        self.assertGreater(rc["Z_Tension"]["aucc_mean"], rc["Z_LocalGate_Null"]["aucc_mean"] + 0.05)

        rd = regimes["regime_d_second_machine_confound_null"]["models"]
        self.assertGreaterEqual(rd["SecondMachine_M1M2"]["aucc_mean"], rd["Z_Tension"]["aucc_mean"])


if __name__ == "__main__":
    unittest.main()
