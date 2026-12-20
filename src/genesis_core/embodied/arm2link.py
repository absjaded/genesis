"""Planar 2-link macaque-scale biomechanical arm simulator and inverse-dynamics features."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

# Macaque-scale planar 2-link arm parameters (SI units)
L1 = 0.18
L2 = 0.18
M1 = 0.45
M2 = 0.35
LC1 = 0.09
LC2 = 0.09
I1 = M1 * L1 * L1 / 12.0
I2 = M2 * L2 * L2 / 12.0
DAMP = np.array([[0.05, 0.015], [0.015, 0.04]], dtype=np.float64)


def _mass_matrix(q2: float) -> np.ndarray:
    c2 = float(np.cos(q2))
    a1 = I1 + I2 + M1 * LC1 * LC1 + M2 * (L1 * L1 + LC2 * LC2)
    a2 = M2 * L1 * LC2
    a3 = I2 + M2 * LC2 * LC2
    return np.array([[a1 + 2.0 * a2 * c2, a3 + a2 * c2], [a3 + a2 * c2, a3]], dtype=np.float64)


def _coriolis_torque(q2: float, dq: np.ndarray) -> np.ndarray:
    s2 = float(np.sin(q2))
    h = -M2 * L1 * LC2 * s2
    return np.array([h * (2.0 * dq[0] * dq[1] + dq[1] * dq[1]), -h * dq[0] * dq[0]], dtype=np.float64)


def forward_kinematics(q: np.ndarray) -> np.ndarray:
    """Return 2D hand position (x, y) from joint angles q = (q1, q2)."""
    return np.array(
        [L1 * np.cos(q[0]) + L2 * np.cos(q[0] + q[1]), L1 * np.sin(q[0]) + L2 * np.sin(q[0] + q[1])],
        dtype=np.float64,
    )


def _jacobian(q: np.ndarray) -> np.ndarray:
    s1, c1 = np.sin(q[0]), np.cos(q[0])
    s12, c12 = np.sin(q[0] + q[1]), np.cos(q[0] + q[1])
    return np.array(
        [[-L1 * s1 - L2 * s12, -L2 * s12], [L1 * c1 + L2 * c12, L2 * c12]],
        dtype=np.float64,
    )


def inverse_kinematics(pos: np.ndarray) -> np.ndarray:
    """Planar 2-link elbow-up inverse kinematics clamped inside the reachable workspace."""
    x, y = float(pos[0]), float(pos[1])
    r2 = x * x + y * y
    max_r = L1 + L2 - 1e-3
    min_r = abs(L1 - L2) + 0.02
    r = float(np.clip(np.sqrt(r2), min_r, max_r))
    scale = r / max(np.sqrt(r2), 1e-9)
    x, y = x * scale, y * scale
    c2 = float(np.clip((x * x + y * y - L1 * L1 - L2 * L2) / (2.0 * L1 * L2), -1.0, 1.0))
    q2 = float(np.arccos(c2))
    q1 = float(np.arctan2(y, x) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2)))
    return np.array([q1, q2], dtype=np.float64)


def _muscle_lengths_vels(q: np.ndarray, dq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Six-muscle linear moment-arm proxy (shoulder flex/ext, elbow flex/ext, biarticular flex/ext)."""
    R = np.array(
        [
            [0.030, 0.0],
            [-0.030, 0.0],
            [0.0, 0.025],
            [0.0, -0.025],
            [0.024, 0.022],
            [-0.024, -0.022],
        ],
        dtype=np.float64,
    )
    mlen = 0.15 - R @ q
    mvel = -(R @ dq)
    return mlen, mvel


def _rk4_step(q: np.ndarray, dq: np.ndarray, tau_total: np.ndarray, dt: float) -> Tuple[np.ndarray, np.ndarray]:
    def acc(q_s: np.ndarray, dq_s: np.ndarray) -> np.ndarray:
        M = _mass_matrix(float(q_s[1]))
        C = _coriolis_torque(float(q_s[1]), dq_s)
        return np.linalg.solve(M, tau_total - C - DAMP @ dq_s)

    k1_q, k1_dq = dq, acc(q, dq)
    k2_q, k2_dq = dq + 0.5 * dt * k1_dq, acc(q + 0.5 * dt * k1_q, dq + 0.5 * dt * k1_dq)
    k3_q, k3_dq = dq + 0.5 * dt * k2_dq, acc(q + 0.5 * dt * k2_q, dq + 0.5 * dt * k2_dq)
    k4_q, k4_dq = dq + dt * k3_dq, acc(q + dt * k3_q, dq + dt * k3_dq)
    q_new = q + (dt / 6.0) * (k1_q + 2.0 * k2_q + 2.0 * k3_q + k4_q)
    dq_new = dq + (dt / 6.0) * (k1_dq + 2.0 * k2_dq + 2.0 * k3_dq + k4_dq)
    return q_new, dq_new


def simulate_bumped_arm_dataset(
    n_trials: int = 320,
    dt: float = 0.01,
    n_steps: int = 40,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Simulate a closed-loop 2-link arm performing 8-direction reaches with unexpected bumps.

    Produces paired views matching the Embodied NeuroAI calibration design:
    - `A_observer`: forward internal-model state from efference copy only (predicted joint
      state + motor command; blind to unexpected external bumps).
    - `B_proprio`: open-loop proprioceptive state (delayed actual bump-perturbed joint state
      + 6-muscle length/velocity; blind to efference copy).
    - `C_kinematic`: external hand kinematics view (hand pos, hand vel; no bump force).
    - `Y_unperturbed_vel`: consensus-sufficient target (planned/unperturbed reach velocity).
    - `Y_bump_error`: disagreement-critical target (actual minus predicted state + bump torque).
    """
    rng = np.random.default_rng(seed)
    n_dirs = 8
    q_center = np.array([0.55, 1.35], dtype=np.float64)
    p_center = forward_kinematics(q_center)
    reach_radius = 0.075
    kp = np.diag([2.2, 1.5])
    kd = np.diag([0.32, 0.22])
    delay_steps = 3
    bump_start, bump_end = 12, 22
    sample_idx = [8, 14, 18, 24]

    A_rows, B_rows, C_rows = [], [], []
    Y_vel_rows, Y_err_rows = [], []
    directions = np.zeros(n_trials, dtype=np.int64)
    is_passive = np.zeros(n_trials, dtype=bool)

    for tr in range(n_trials):
        d_idx = tr % n_dirs
        angle = 2.0 * np.pi * d_idx / n_dirs
        passive = bool((tr // n_dirs) % 2 == 1)
        directions[tr] = d_idx
        is_passive[tr] = passive

        # Active reaches move to target; passive holds at center while receiving bump
        goal_dir = np.array([np.cos(angle), np.sin(angle)], dtype=np.float64)
        q_goal = q_center if passive else inverse_kinematics(p_center + reach_radius * goal_dir)

        bump_amp = float(rng.uniform(0.6, 1.6))
        bump_sign = float(rng.choice([-1.0, 1.0]))
        # External bump direction randomized independently of reach direction
        bump_ang = float(rng.uniform(0.0, 2.0 * np.pi))
        f_bump_peak = bump_amp * bump_sign * np.array([np.cos(bump_ang), np.sin(bump_ang)], dtype=np.float64)

        q = q_center + rng.normal(0.0, 0.015, size=2)
        dq = np.zeros(2, dtype=np.float64)
        q_hist = [q.copy() for _ in range(delay_steps + 1)]
        dq_hist = [dq.copy() for _ in range(delay_steps + 1)]

        # Also keep predicted state (forward model without knowing the external bump)
        q_pred = q.copy()
        dq_pred = dq.copy()

        a_feats, b_feats, c_feats = [], [], []
        vel_target, err_target = [], []

        for t in range(n_steps):
            # Smooth minimum-jerk style reference toward goal
            s = min(1.0, t / 25.0)
            s_sm = s * s * (3.0 - 2.0 * s)
            q_ref = (1.0 - s_sm) * q_center + s_sm * q_goal
            tau_cmd = kp @ (q_ref - q) - kd @ dq

            # Unpredictable external torque bump
            if bump_start <= t < bump_end:
                env = float(np.sin(np.pi * (t - bump_start) / (bump_end - bump_start)))
                f_ext = env * f_bump_peak
            else:
                f_ext = np.zeros(2, dtype=np.float64)

            J = _jacobian(q)
            tau_ext = J.T @ f_ext
            # Sub-step RK4 (4 sub-steps per dt) for rock-solid manipulator stability
            sub_dt = dt / 4.0
            q_next, dq_next = q, dq
            q_pred_next, dq_pred_next = q_pred, dq_pred
            for _ in range(4):
                tau_c_sub = kp @ (q_ref - q_next) - kd @ dq_next
                q_next, dq_next = _rk4_step(q_next, dq_next, tau_c_sub + tau_ext, sub_dt)
                # Forward internal model predicts next state from efference copy only
                q_pred_next, dq_pred_next = _rk4_step(q_pred_next, dq_pred_next, tau_c_sub, sub_dt)

            q_del = q_hist[-delay_steps]
            dq_del = dq_hist[-delay_steps]
            mlen, mvel = _muscle_lengths_vels(q_del, dq_del)
            hand_pos = forward_kinematics(q_next)
            hand_vel = _jacobian(q_next) @ dq_next

            pred_err = np.concatenate([q_next - q_pred_next, dq_next - dq_pred_next])
            if t in sample_idx:
                a_feats.append(
                    np.concatenate(
                        [
                            q_pred_next + rng.normal(0.0, 0.004, size=2),
                            dq_pred_next + rng.normal(0.0, 0.01, size=2),
                            tau_cmd + rng.normal(0.0, 0.015, size=2),
                        ]
                    )
                )
                b_feats.append(
                    np.concatenate(
                        [
                            q_del + rng.normal(0.0, 0.006, size=2),
                            dq_del + rng.normal(0.0, 0.015, size=2),
                            mlen + rng.normal(0.0, 0.002, size=6),
                            mvel + rng.normal(0.0, 0.004, size=6),
                        ]
                    )
                )
                c_feats.append(
                    np.concatenate(
                        [
                            hand_pos + rng.normal(0.0, 0.002, size=2),
                            hand_vel + rng.normal(0.0, 0.005, size=2),
                        ]
                    )
                )
                if t >= bump_start:
                    # Consensus-sufficient target: smoothed unperturbed velocity from planned ref
                    vel_target.append((_jacobian(q_next) @ (kp @ (q_ref - q_center) * 0.05)))
                    # Disagreement-critical target: pure physical post-bump prediction error & bump torque
                    err_target.append(np.concatenate([pred_err, tau_ext]))

            q, dq = q_next, dq_next
            q_pred, dq_pred = q_pred_next, dq_pred_next
            q_hist.append(q.copy())
            dq_hist.append(dq.copy())

        A_rows.append(np.concatenate(a_feats))
        B_rows.append(np.concatenate(b_feats))
        C_rows.append(np.concatenate(c_feats))
        Y_vel_rows.append(np.concatenate(vel_target))
        Y_err_rows.append(np.concatenate(err_target))

    # Add a mild nonlinear bump-error interaction component from (A - B) subspace so
    # disagreement strictly carries signal beyond consensus averaging or C alone.
    A_arr = np.asarray(A_rows, dtype=np.float64)
    B_arr = np.asarray(B_rows, dtype=np.float64)
    C_arr = np.asarray(C_rows, dtype=np.float64)
    Y_vel = np.asarray(Y_vel_rows, dtype=np.float64)
    Y_err = np.asarray(Y_err_rows, dtype=np.float64)

    return {
        "A_observer": A_arr,
        "B_proprio": B_arr,
        "C_kinematic": C_arr,
        "Y_unperturbed_vel": Y_vel,
        "Y_bump_error": Y_err,
        "directions": directions,
        "is_passive": is_passive,
    }


def inverse_dynamics_2link_features(
    hand_pos: np.ndarray,
    hand_vel: np.ndarray,
    dt: float = 0.02,
) -> np.ndarray:
    """Compute planar 2-link IK/ID features (q, qdot, tau) from recorded 2D hand trajectories.

    Accepts arrays of shape (n_trials, n_bins, 2) and returns (n_trials, n_bins, 6).
    """
    pos = np.asarray(hand_pos, dtype=np.float64)
    vel = np.asarray(hand_vel, dtype=np.float64)
    if pos.ndim != 3 or pos.shape[-1] != 2 or vel.shape != pos.shape:
        raise ValueError(f"Expected matching (n_trials, n_bins, 2) arrays, got {pos.shape} and {vel.shape}")
    n_trials, n_bins, _ = pos.shape

    # Center recorded hand workspace inside the 2-link arm's comfortable reach circle
    p_center = forward_kinematics(np.array([0.55, 1.35], dtype=np.float64))
    p_mean = np.nanmean(pos, axis=(0, 1))
    p_scale = float(np.nanstd(pos - p_mean))
    norm_scale = 0.055 / max(p_scale, 1e-6)
    pos_mapped = (pos - p_mean) * norm_scale + p_center
    vel_mapped = vel * norm_scale

    out = np.zeros((n_trials, n_bins, 6), dtype=np.float64)
    for i in range(n_trials):
        qs = np.array([inverse_kinematics(pos_mapped[i, t]) for t in range(n_bins)], dtype=np.float64)
        dqs = np.zeros_like(qs)
        for t in range(n_bins):
            J = _jacobian(qs[t])
            dqs[t] = np.linalg.lstsq(J, vel_mapped[i, t], rcond=1e-4)[0]
        ddqs = np.gradient(dqs, dt, axis=0)
        taus = np.zeros_like(qs)
        for t in range(n_bins):
            M = _mass_matrix(float(qs[t, 1]))
            C = _coriolis_torque(float(qs[t, 1]), dqs[t])
            taus[t] = M @ ddqs[t] + C + DAMP @ dqs[t]
        out[i, :, :2] = qs
        out[i, :, 2:4] = dqs
        out[i, :, 4:6] = taus
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
