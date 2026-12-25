"""Pure-NumPy self-supervised sensorimotor forward dynamics RNN (zero PyTorch dependency)."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

import numpy as np


def _ortho_matrix(rng: np.random.Generator, dim: int, radius: float = 0.85) -> np.ndarray:
    mat = rng.normal(size=(dim, dim))
    q, _ = np.linalg.qr(mat)
    return (q * radius).astype(np.float64)


class SensorimotorForwardRNN:
    """Single-layer tanh RNN trained with exact full-sequence BPTT and Adam.

    Learns one-step-ahead physical dynamics `y_{t+1} = f(x_{<=t})` from purely
    proprioceptive/kinematic state sequences, with zero access to neural spikes,
    external force labels, or active/passive regime labels.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 32,
        seed: int = 42,
    ) -> None:
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.hidden_dim = int(hidden_dim)
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)
        lim_ih = np.sqrt(1.0 / max(1, self.in_dim + self.hidden_dim))
        lim_ho = np.sqrt(1.0 / max(1, self.hidden_dim + self.out_dim))
        self.W_ih = rng.uniform(-lim_ih, lim_ih, size=(self.in_dim, self.hidden_dim))
        self.W_hh = _ortho_matrix(rng, self.hidden_dim, radius=0.85)
        self.b_h = np.zeros(self.hidden_dim, dtype=np.float64)
        self.W_ho = rng.uniform(-lim_ho, lim_ho, size=(self.hidden_dim, self.out_dim))
        self.b_o = np.zeros(self.out_dim, dtype=np.float64)
        self.train_loss_history_: List[float] = []

    def _forward_seq(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n, T, _ = X.shape
        H = np.zeros((n, T, self.hidden_dim), dtype=np.float64)
        h_prev = np.zeros((n, self.hidden_dim), dtype=np.float64)
        for t in range(T):
            h_curr = np.tanh(X[:, t, :] @ self.W_ih + h_prev @ self.W_hh + self.b_h)
            H[:, t, :] = h_curr
            h_prev = h_curr
        # Predict t+1 from h_t for t = 0 .. T-2
        Y_hat = H[:, :-1, :] @ self.W_ho + self.b_o
        return H, Y_hat

    def _backward_batch(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        weight_decay: float,
    ) -> Tuple[float, Dict[str, np.ndarray]]:
        n, T, _ = X.shape
        H, Y_hat = self._forward_seq(X)
        diff = Y_hat - Y
        denom = float(max(1, diff.size))
        loss = float(np.mean(diff ** 2))
        dY = (2.0 / denom) * diff

        dW_ho = np.einsum("nth,nto->ho", H[:, :-1, :], dY) + weight_decay * self.W_ho
        db_o = np.sum(dY, axis=(0, 1))
        dH_out = np.einsum("nto,ho->nth", dY, self.W_ho)

        dW_ih = np.zeros_like(self.W_ih)
        dW_hh = np.zeros_like(self.W_hh)
        db_h = np.zeros_like(self.b_h)
        dh_next = np.zeros((n, self.hidden_dim), dtype=np.float64)

        for t in range(T - 2, -1, -1):
            dh = dH_out[:, t, :] + dh_next
            dtanh = dh * (1.0 - H[:, t, :] ** 2)
            dW_ih += X[:, t, :].T @ dtanh
            h_prev = H[:, t - 1, :] if t > 0 else np.zeros((n, self.hidden_dim), dtype=np.float64)
            dW_hh += h_prev.T @ dtanh
            db_h += np.sum(dtanh, axis=0)
            dh_next = dtanh @ self.W_hh.T

        dW_ih += weight_decay * self.W_ih
        dW_hh += weight_decay * self.W_hh
        grads = {
            "W_ih": dW_ih,
            "W_hh": dW_hh,
            "b_h": db_h,
            "W_ho": dW_ho,
            "b_o": db_o,
        }
        return loss, grads

    def fit(
        self,
        X_tr: np.ndarray,
        Y_tr: np.ndarray,
        epochs: int = 120,
        lr: float = 8e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 64,
        clip_norm: float = 2.0,
    ) -> Dict[str, Any]:
        """Train via full-sequence BPTT with Adam and global gradient-norm clipping."""
        X_arr = np.asarray(X_tr, dtype=np.float64)
        Y_arr = np.asarray(Y_tr, dtype=np.float64)
        n = X_arr.shape[0]
        if Y_arr.shape[1] != X_arr.shape[1] - 1:
            raise ValueError(
                f"Expected Y length T-1={X_arr.shape[1]-1}, got {Y_arr.shape[1]}"
            )

        rng = np.random.default_rng(self.seed + 17)
        param_names = ("W_ih", "W_hh", "b_h", "W_ho", "b_o")
        m = {k: np.zeros_like(getattr(self, k)) for k in param_names}
        v = {k: np.zeros_like(getattr(self, k)) for k in param_names}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        history: List[float] = []

        bs = min(max(1, int(batch_size)), n)
        for _ in range(int(epochs)):
            perm = rng.permutation(n)
            ep_loss = 0.0
            n_batches = 0
            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                loss, grads = self._backward_batch(X_arr[idx], Y_arr[idx], weight_decay)
                ep_loss += loss
                n_batches += 1

                gnorm_sq = sum(float(np.sum(grads[k] ** 2)) for k in param_names)
                gnorm = float(np.sqrt(gnorm_sq))
                if gnorm > clip_norm > 0.0:
                    scale = clip_norm / gnorm
                    for k in param_names:
                        grads[k] = grads[k] * scale

                step += 1
                bc1 = 1.0 - beta1 ** step
                bc2 = 1.0 - beta2 ** step
                for k in param_names:
                    g = grads[k]
                    m[k] = beta1 * m[k] + (1.0 - beta1) * g
                    v[k] = beta2 * v[k] + (1.0 - beta2) * (g ** 2)
                    m_hat = m[k] / bc1
                    v_hat = v[k] / bc2
                    setattr(self, k, getattr(self, k) - lr * m_hat / (np.sqrt(v_hat) + eps))
            history.append(ep_loss / max(1, n_batches))

        self.train_loss_history_ = history
        return {
            "train_loss_history": history,
            "train_r2": self.score_r2(X_arr, Y_arr),
        }

    def encode(self, X: np.ndarray) -> np.ndarray:
        H, _ = self._forward_seq(np.asarray(X, dtype=np.float64))
        return H

    def predict(self, X: np.ndarray) -> np.ndarray:
        _, Y_hat = self._forward_seq(np.asarray(X, dtype=np.float64))
        return Y_hat

    def score_r2(self, X: np.ndarray, Y: np.ndarray) -> float:
        Y_arr = np.asarray(Y, dtype=np.float64)
        Y_hat = self.predict(X)
        sse = float(np.sum((Y_arr - Y_hat) ** 2))
        mu = Y_arr.mean(axis=(0, 1), keepdims=True)
        sst = float(np.sum((Y_arr - mu) ** 2))
        return float(1.0 - sse / max(sst, 1e-12))


def build_sensorimotor_io(data: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Build strictly proprioceptive/kinematic inputs and next-step dynamics targets.

    Inputs (n_trials, T, 18): [hand_pos(2), hand_vel(2), joint_ang(7), joint_vel(7)].
    Targets (n_trials, T-1, 8): next-step [hand_vel_{t+1}(2), force_{t+1}(6)].
    Zero neural spikes and zero active/passive labels enter either array.
    """
    X_seq = np.concatenate(
        [data["hand_pos"], data["hand_vel"], data["joint_ang"], data["joint_vel"]],
        axis=2,
    ).astype(np.float64)
    Y_seq = np.concatenate(
        [data["hand_vel"][:, 1:, :], data["force"][:, 1:, :]],
        axis=2,
    ).astype(np.float64)
    X_seq = np.nan_to_num(X_seq, nan=0.0, posinf=0.0, neginf=0.0)
    Y_seq = np.nan_to_num(Y_seq, nan=0.0, posinf=0.0, neginf=0.0)
    return X_seq, Y_seq


def _standardize_seq_train_test(
    X_tr: np.ndarray,
    X_te: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    mu = X_tr.mean(axis=(0, 1), keepdims=True)
    sd = np.maximum(X_tr.std(axis=(0, 1), keepdims=True), 1e-6)
    return (X_tr - mu) / sd, (X_te - mu) / sd


def make_oof_rnn_provider(
    data: Dict[str, np.ndarray],
    window_start: int,
    window_end: int,
    hidden_dim: int = 32,
    epochs: int = 120,
    lr: float = 8e-3,
    seed: int = 42,
) -> Callable[[np.ndarray, np.ndarray, int], Tuple[np.ndarray, np.ndarray, Dict[str, float]]]:
    """Return a strictly out-of-fold SensorimotorForwardRNN hidden-state provider."""
    X_all, Y_all = build_sensorimotor_io(data)

    def _provider(
        tr_idx: np.ndarray,
        te_idx: np.ndarray,
        fold_idx: int,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        X_tr, X_te = _standardize_seq_train_test(X_all[tr_idx], X_all[te_idx])
        Y_tr, Y_te = _standardize_seq_train_test(Y_all[tr_idx], Y_all[te_idx])
        model = SensorimotorForwardRNN(
            in_dim=X_tr.shape[2],
            out_dim=Y_tr.shape[2],
            hidden_dim=hidden_dim,
            seed=seed + fold_idx * 31,
        )
        fit_info = model.fit(X_tr, Y_tr, epochs=epochs, lr=lr)
        test_r2 = model.score_r2(X_te, Y_te)

        # Also report velocity-only and force-only held-out R^2
        Y_hat = model.predict(X_te)
        def _sub_r2(sl: slice) -> float:
            sse = float(np.sum((Y_te[:, :, sl] - Y_hat[:, :, sl]) ** 2))
            mu = Y_te[:, :, sl].mean(axis=(0, 1), keepdims=True)
            sst = float(np.sum((Y_te[:, :, sl] - mu) ** 2))
            return float(1.0 - sse / max(sst, 1e-12))

        H_tr = model.encode(X_tr)[:, window_start:window_end, :].reshape(len(tr_idx), -1)
        H_te = model.encode(X_te)[:, window_start:window_end, :].reshape(len(te_idx), -1)
        M_tr, M_te = _standardize_seq_train_test(H_tr[:, None, :], H_te[:, None, :])
        meta = {
            "train_dyn_r2": float(fit_info["train_r2"]),
            "test_dyn_r2": float(test_r2),
            "test_vel_r2": _sub_r2(slice(0, 2)),
            "test_force_r2": _sub_r2(slice(2, 8)),
        }
        return M_tr[:, 0, :], M_te[:, 0, :], meta

    return _provider
