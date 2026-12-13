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
from genesis_core.joint_probe.constructors import (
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
