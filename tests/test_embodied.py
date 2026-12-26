"""Unit tests for the Embodied NeuroAI track (spectral RSA + 2-link arm)."""

from __future__ import annotations

import unittest

import numpy as np

from genesis_core.embodied.arm2link import inverse_dynamics_2link_features, simulate_bumped_arm_dataset
from genesis_core.embodied.sensorimotor_model import SensorimotorForwardRNN
from genesis_core.spectral_rsa import (
    audit_spectral_rsa,
    centered_midranks,
    pairwise_distance_vector,
    partition_covariance_gap,
    row_sum_alignment,
    vertex_hubness_energy,
)
from genesis_core.joint_probe.audit_pair import audit_pair


class EmbodiedTests(unittest.TestCase):
    def test_vertex_hubness_energy_exact_extremes(self) -> None:
        n = 10
        rng = np.random.default_rng(7)
        iu0, iu1 = np.triu_indices(n, k=1)

        # Purely vertex-additive vector: x_{ij} = h_i + h_j with sum h_i = 0 => eta(x) == 1
        h = rng.normal(size=n)
        h -= h.mean()
        x_add = h[iu0] + h[iu1]
        self.assertAlmostEqual(vertex_hubness_energy(x_add, n), 1.0, places=12)

        # Project a random edge vector orthogonal to vertex-additive subspace => eta(x) == 0
        # Using a balanced binary partition indicator z (equal class sizes => M_inc z == 0)
        labels = np.array([0] * 5 + [1] * 5)
        z = (labels[iu0] == labels[iu1]).astype(np.float64)
        z -= z.mean()
        self.assertAlmostEqual(vertex_hubness_energy(z, n), 0.0, places=12)

    def test_centered_midranks_tie_deficit(self) -> None:
        # No ties -> delta == 0
        x, delta = centered_midranks(np.array([3.0, 1.0, 4.0, 2.0, 5.0, 0.0]))
        self.assertAlmostEqual(delta, 0.0, places=12)
        self.assertAlmostEqual(float(x.sum()), 0.0, places=12)
        # All tied -> delta == 1 and x == 0
        x_all, delta_all = centered_midranks(np.ones(6))
        self.assertAlmostEqual(delta_all, 1.0, places=12)
        self.assertTrue(np.allclose(x_all, 0.0))

    def test_partition_covariance_gap_exact_balanced_and_unbalanced(self) -> None:
        # Balanced C=4, m=5 (n=20): exact K(n) = 2/(n*(n-3)) and v1 - v2 < 0
        bal = partition_covariance_gap([5, 5, 5, 5])
        expected_K = 2.0 / (20.0 * 17.0)
        expected_gap = -(3.0 * 5.0 * 4.0) / (19.0 * 18.0 * 17.0)
        self.assertAlmostEqual(bal["K_n"], expected_K, places=14)
        self.assertAlmostEqual(bal["v1_minus_v2"], expected_gap, places=14)
        self.assertLess(bal["v1_minus_v2"], 0.0)
        self.assertAlmostEqual(bal["var_alpha"], 0.0, places=14)

        # Strongly unbalanced -> v1 - v2 > 0 and var_alpha > 0
        unbal = partition_covariance_gap([14, 2, 2, 2])
        self.assertGreater(unbal["v1_minus_v2"], 0.0)
        self.assertGreater(unbal["var_alpha"], 0.0)

    def test_row_sum_alignment_sign(self) -> None:
        n = 12
        rng = np.random.default_rng(11)
        iu0, iu1 = np.triu_indices(n, k=1)
        h = rng.normal(size=n)
        h -= h.mean()
        x = h[iu0] + h[iu1]
        self.assertAlmostEqual(row_sum_alignment(x, x, n), 1.0, places=12)
        self.assertAlmostEqual(row_sum_alignment(x, -x, n), -1.0, places=12)

    def test_arm2link_simulation_and_inverse_dynamics(self) -> None:
        sim = simulate_bumped_arm_dataset(n_trials=80, seed=123)
        for key in ("A_observer", "B_proprio", "C_kinematic", "Y_unperturbed_vel", "Y_bump_error"):
            self.assertEqual(sim[key].shape[0], 80)
            self.assertTrue(np.all(np.isfinite(sim[key])))
        # Inverse dynamics on synthetic 2D hand trajectory
        rng = np.random.default_rng(9)
        pos = rng.normal(0.0, 0.02, size=(6, 10, 2))
        vel = rng.normal(0.0, 0.05, size=(6, 10, 2))
        id_feat = inverse_dynamics_2link_features(pos, vel, dt=0.02)
        self.assertEqual(id_feat.shape, (6, 10, 6))
        self.assertTrue(np.all(np.isfinite(id_feat)))

        # Quick audit_pair canary check on simulated arm data
        rec = audit_pair(
            sim["A_observer"],
            sim["B_proprio"],
            sim["Y_bump_error"],
            capacities=[2, 4],
            n_splits=3,
            seed=123,
        )
        self.assertTrue(rec["checks"]["leakage_canary"]["passed"])

    def test_audit_spectral_rsa_smoke(self) -> None:
        rng = np.random.default_rng(5)
        n = 48
        g = rng.normal(size=(n, 1))
        X = g + 0.1 * rng.normal(size=(n, 6))
        Y = 0.8 * g + 0.2 * rng.normal(size=(n, 6))
        labels = np.repeat(np.arange(4), n // 4)
        res = audit_spectral_rsa(
            X, Y, labels=labels, sample_sizes=[24, 48], n_classes=4, n_subsamples=3, n_perms=20, seed=5
        )
        last = res["subsample_curve"][-1]
        self.assertGreater(res["eta_x"], 0.2)
        self.assertIn("mean_eta_y", last)
        self.assertIn("mean_b2", last["balanced"])
        self.assertIn("within_K_n_y", last["balanced"])
        self.assertIn("ratio_vs_balanced_b2", last["unbalanced"])
        self.assertTrue(last["balanced"]["within_K_n"])
        self.assertTrue(last["balanced"]["within_K_n_y"])
        self.assertGreater(
            last["unbalanced"]["mean_a2"],
            last["balanced"]["mean_a2"],
        )

    def test_sensorimotor_forward_rnn_bptt_trains_cleanly(self) -> None:
        rng = np.random.default_rng(19)
        n, T, d_in = 64, 12, 4
        t = np.linspace(0.0, 2.0 * np.pi, T)
        phases = rng.uniform(0.0, 2.0 * np.pi, size=(n, 1))
        X = np.stack(
            [
                np.sin(t[None, :] + phases),
                np.cos(t[None, :] + phases),
                np.sin(2.0 * t[None, :] + 0.5 * phases),
                np.cos(2.0 * t[None, :] + 0.5 * phases),
            ],
            axis=2,
        )
        Y = X[:, 1:, :2]

        rnn = SensorimotorForwardRNN(in_dim=d_in, out_dim=2, hidden_dim=16, seed=19)
        info = rnn.fit(X[:48], Y[:48], epochs=80, lr=1e-2, batch_size=24)
        hist = info["train_loss_history"]
        self.assertLess(hist[-1], hist[0] * 0.15)
        H_te = rnn.encode(X[48:])
        self.assertEqual(H_te.shape, (16, T, 16))
        self.assertTrue(np.all(np.isfinite(H_te)))
        self.assertGreater(rnn.score_r2(X[48:], Y[48:]), 0.85)

        # Determinism check
        rnn2 = SensorimotorForwardRNN(in_dim=d_in, out_dim=2, hidden_dim=16, seed=19)
        rnn2.fit(X[:48], Y[:48], epochs=80, lr=1e-2, batch_size=24)
        np.testing.assert_allclose(rnn2.encode(X[48:]), H_te, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
