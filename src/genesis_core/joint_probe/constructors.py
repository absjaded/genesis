"""Unsupervised joint representation constructors and matched controls.

Every constructor adheres strictly to the Stage-2 constraint-built contract:
`fit(N_train, M1_train, M2_train=None)` and `transform(N, M1, M2=None) -> np.ndarray`
with exact output shape `(n_samples, capacity)` and zero access to downstream targets `Y`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from .metrics import fit_fast_ridge_loocv, predict_fast_ridge


ALPHAS = np.logspace(-2, 4, 13)


def _fit_scaler_and_scale(X_train: np.ndarray) -> Tuple[StandardScaler, float, np.ndarray]:
    """Fit StandardScaler on train only and return Frobenius normalization factor."""
    scaler = StandardScaler(with_mean=True, with_std=True)
    Xs = scaler.fit_transform(X_train)
    Xs = np.nan_to_num(Xs, nan=0.0, posinf=0.0, neginf=0.0)
    frob = float(np.linalg.norm(Xs, ord="fro")) / np.sqrt(max(1, Xs.shape[0]))
    scale = max(frob, 1e-8)
    return scaler, scale, Xs / scale


def _apply_scaler(X: np.ndarray, scaler: StandardScaler, scale: float) -> np.ndarray:
    """Apply saved train scaler and Frobenius scale."""
    Xs = scaler.transform(X)
    Xs = np.nan_to_num(Xs, nan=0.0, posinf=0.0, neginf=0.0)
    return Xs / scale


def _fit_pca_proj(X_train: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return train mean and right singular projection matrix of shape (d, k), zero-padded if needed."""
    mean = X_train.mean(axis=0, keepdims=True)
    Xc = X_train - mean
    n, d = Xc.shape
    if k <= 0:
        return mean, np.zeros((d, 0), dtype=np.float64)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    r = min(k, vt.shape[0])
    V = np.zeros((d, k), dtype=np.float64)
    V[:, :r] = vt[:r].T
    return mean, V


def _apply_pca_proj(X: np.ndarray, mean: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Project X using saved train mean and right singular vectors."""
    if V.shape[1] == 0:
        return np.zeros((X.shape[0], 0), dtype=np.float64)
    return (X - mean) @ V


def _fit_spectral_block(blk: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
    """Center block on train and scale by scalar leading singular value / sqrt(n), preserving rank."""
    blk_mean = blk.mean(axis=0, keepdims=True)
    blk_c = blk - blk_mean
    blk_c = np.nan_to_num(blk_c, nan=0.0, posinf=0.0, neginf=0.0)
    if blk_c.shape[1] == 0:
        return blk_mean, 1.0, blk_c
    s0 = float(np.linalg.svd(blk_c, compute_uv=False)[0]) / np.sqrt(max(1, blk_c.shape[0]))
    scale = max(s0, 1e-6)
    return blk_mean, scale, blk_c / scale


def _apply_spectral_block(blk: np.ndarray, blk_mean: np.ndarray, scale: float) -> np.ndarray:
    blk_c = blk - blk_mean
    blk_c = np.nan_to_num(blk_c, nan=0.0, posinf=0.0, neginf=0.0)
    return blk_c / scale


def _fit_rcca(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    k: int,
    reg: float = 1e-1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit regularized CCA via exact thin-SVD dual identity (avoids d x d eigh).

    Returns (mean_x, mean_y, W_x, W_y, corrs) mapping centered views to canonical coordinates of dim `k`.
    """
    mx = X_tr.mean(axis=0, keepdims=True)
    my = Y_tr.mean(axis=0, keepdims=True)
    Xc = X_tr - mx
    Yc = Y_tr - my
    n = max(1, Xc.shape[0])

    Ux, sx, Vtx = np.linalg.svd(Xc, full_matrices=False)
    Uy, sy, Vty = np.linalg.svd(Yc, full_matrices=False)
    denom_x = np.sqrt(np.maximum((sx ** 2) / n + reg, 1e-12))
    denom_y = np.sqrt(np.maximum((sy ** 2) / n + reg, 1e-12))
    fx = (sx / np.sqrt(n)) / denom_x
    fy = (sy / np.sqrt(n)) / denom_y

    M = (fx[:, None] * (Ux.T @ Uy)) * fy[None, :]
    P, _, Qt = np.linalg.svd(M, full_matrices=False)
    r = min(k, P.shape[1])

    Wx = np.zeros((Xc.shape[1], k), dtype=np.float64)
    Wy = np.zeros((Yc.shape[1], k), dtype=np.float64)
    Wx[:, :r] = Vtx.T @ (P[:, :r] / denom_x[:, None])
    Wy[:, :r] = Vty.T @ (Qt[:r, :].T / denom_y[:, None])

    # Normalize each canonical direction on train for balanced scale
    ux_tr = Xc @ Wx
    uy_tr = Yc @ Wy
    std_x = np.maximum(ux_tr.std(axis=0, keepdims=True), 1e-6)
    std_y = np.maximum(uy_tr.std(axis=0, keepdims=True), 1e-6)
    Wx = Wx / std_x
    Wy = Wy / std_y

    ux_norm = (Xc @ Wx) - (Xc @ Wx).mean(axis=0, keepdims=True)
    uy_norm = (Yc @ Wy) - (Yc @ Wy).mean(axis=0, keepdims=True)
    corrs = np.clip(np.sum(ux_norm * uy_norm, axis=0) / n, 0.0, 1.0)
    return mx, my, Wx, Wy, corrs


def _cosine_similarity_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine similarity between rows of A and B."""
    na = np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-8)
    nb = np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-8)
    return (A / na) @ (B / nb).T


def _pairwise_sqdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Compute pairwise squared Euclidean distance between rows of normalized A and B."""
    na = np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-8)
    nb = np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-8)
    An = A / na
    Bn = B / nb
    return np.maximum(0.0, 2.0 - 2.0 * (An @ Bn.T))


class BaseConstructor:
    """Abstract base for matched-capacity unsupervised representation constructors."""

    name: str = "base"
    requires_m2: bool = False

    def __init__(self, capacity: int, seed: int = 42):
        self.capacity = int(capacity)
        self.seed = int(seed)

    def fit(
        self,
        N_tr: np.ndarray,
        M1_tr: np.ndarray,
        M2_tr: Optional[np.ndarray] = None,
    ) -> "BaseConstructor":
        raise NotImplementedError

    def transform(
        self,
        N: np.ndarray,
        M1: np.ndarray,
        M2: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        raise NotImplementedError

    def fit_transform(
        self,
        N_tr: np.ndarray,
        M1_tr: np.ndarray,
        M2_tr: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        self.fit(N_tr, M1_tr, M2_tr)
        return self.transform(N_tr, M1_tr, M2_tr)

    def slice_representation(self, Z: np.ndarray, c: int) -> np.ndarray:
        """Slice pre-computed representation `Z` down to exact capacity `c`."""
        return Z[:, :c]


class SingleViewConstructor(BaseConstructor):
    """PCA/SVD projection of a single source view (`N` or `M1`)."""

    def __init__(self, capacity: int, which: str = "N", seed: int = 42):
        super().__init__(capacity, seed=seed)
        if which not in ("N", "M1"):
            raise ValueError(f"Unsupported view: {which}")
        self.which = which
        self.name = f"{which}_only"

    def fit(
        self,
        N_tr: np.ndarray,
        M1_tr: np.ndarray,
        M2_tr: Optional[np.ndarray] = None,
    ) -> "SingleViewConstructor":
        X = N_tr if self.which == "N" else M1_tr
        self._scaler, self._scale, Xs = _fit_scaler_and_scale(X)
        self._mean, self._V = _fit_pca_proj(Xs, self.capacity)
        return self

    def transform(
        self,
        N: np.ndarray,
        M1: np.ndarray,
        M2: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        X = N if self.which == "N" else M1
        Xs = _apply_scaler(X, self._scaler, self._scale)
        return _apply_pca_proj(Xs, self._mean, self._V)


class ConcatConstructor(BaseConstructor):
    """Frobenius-balanced concatenation `[N, M1]` or `[M1, M2]` compressed to capacity `c`."""

    def __init__(self, capacity: int, mode: str = "NM1", seed: int = 42):
        super().__init__(capacity, seed=seed)
        if mode not in ("NM1", "M1M2"):
            raise ValueError(f"Unsupported concat mode: {mode}")
        self.mode = mode
        self.requires_m2 = mode == "M1M2"
        self.name = "Concat_NM1" if mode == "NM1" else "SecondMachine_M1M2"

    def fit(
        self,
        N_tr: np.ndarray,
        M1_tr: np.ndarray,
        M2_tr: Optional[np.ndarray] = None,
    ) -> "ConcatConstructor":
        A = M1_tr if self.mode == "M1M2" else N_tr
        B = M2_tr if self.mode == "M1M2" else M1_tr
        if B is None:
            raise ValueError(f"{self.name} requires second view.")
        self._sc_a, self._s_a, As = _fit_scaler_and_scale(A)
        self._sc_b, self._s_b, Bs = _fit_scaler_and_scale(B)
        AB = np.hstack([As, Bs])
        self._mean, self._V = _fit_pca_proj(AB, self.capacity)
        return self

    def transform(
        self,
        N: np.ndarray,
        M1: np.ndarray,
        M2: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        A = M1 if self.mode == "M1M2" else N
        B = M2 if self.mode == "M1M2" else M1
        if B is None:
            raise ValueError(f"{self.name} requires second view.")
        As = _apply_scaler(A, self._sc_a, self._s_a)
        Bs = _apply_scaler(B, self._sc_b, self._s_b)
        return _apply_pca_proj(np.hstack([As, Bs]), self._mean, self._V)


class ConsensusCCAConstructor(BaseConstructor):
    """Regularized CCA consensus average `0.5 * (U_N + U_M1)`, erasing disagreement."""

    name = "Consensus_CCA"

    def __init__(self, capacity: int, reg: float = 0.25, seed: int = 42):
        super().__init__(capacity, seed=seed)
        self.reg = reg

    def fit(
        self,
        N_tr: np.ndarray,
        M1_tr: np.ndarray,
        M2_tr: Optional[np.ndarray] = None,
    ) -> "ConsensusCCAConstructor":
        self._sc_n, self._s_n, Ns = _fit_scaler_and_scale(N_tr)
        self._sc_m, self._s_m, Ms = _fit_scaler_and_scale(M1_tr)
        self._mx, self._my, self._Wx, self._Wy, _ = _fit_rcca(
            Ns, Ms, self.capacity, reg=self.reg
        )
        return self

    def transform(
        self,
        N: np.ndarray,
        M1: np.ndarray,
        M2: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        Ns = _apply_scaler(N, self._sc_n, self._s_n)
        Ms = _apply_scaler(M1, self._sc_m, self._s_m)
        un = (Ns - self._mx) @ self._Wx
        um = (Ms - self._my) @ self._Wy
        return 0.5 * (un + um)


class ConsensusBarycenterConstructor(BaseConstructor):
    """Relational Fréchet kernel barycenter (`0.5 * K_N + 0.5 * K_M1`) via Nyström extension."""

    name = "Consensus_Barycenter"

    def __init__(self, capacity: int, max_landmarks: int = 1024, seed: int = 42):
        super().__init__(capacity, seed=seed)
        self.max_landmarks = int(max_landmarks)

    def fit(
        self,
        N_tr: np.ndarray,
        M1_tr: np.ndarray,
        M2_tr: Optional[np.ndarray] = None,
    ) -> "ConsensusBarycenterConstructor":
        self._sc_n, self._s_n, Ns = _fit_scaler_and_scale(N_tr)
        self._sc_m, self._s_m, Ms = _fit_scaler_and_scale(M1_tr)
        if Ns.shape[0] > self.max_landmarks:
            rng = np.random.default_rng(self.seed)
            lm_idx = np.sort(
                rng.choice(Ns.shape[0], size=self.max_landmarks, replace=False)
            )
            Ns_lm = Ns[lm_idx]
            Ms_lm = Ms[lm_idx]
        else:
            Ns_lm = Ns
            Ms_lm = Ms
        self._N_tr = Ns_lm
        self._M_tr = Ms_lm

        Kn = _cosine_similarity_matrix(Ns_lm, Ns_lm)
        Km = _cosine_similarity_matrix(Ms_lm, Ms_lm)
        K_bar = 0.5 * Kn + 0.5 * Km

        # Double-center kernel matrix on landmarks/training set
        n = K_bar.shape[0]
        self._col_mean = K_bar.mean(axis=0, keepdims=True)
        self._grand_mean = float(K_bar.mean())
        Kc = K_bar - self._col_mean - self._col_mean.T + self._grand_mean
        Kc = 0.5 * (Kc + Kc.T)

        eigvals, eigvecs = np.linalg.eigh(Kc)
        idx = np.argsort(eigvals)[::-1]
        eigvals = eigvals[idx]
        eigvecs = eigvecs[:, idx]

        pos = np.maximum(eigvals[: self.capacity], 1e-8)
        r = min(self.capacity, eigvecs.shape[1])
        self._proj = np.zeros((n, self.capacity), dtype=np.float64)
        self._proj[:, :r] = eigvecs[:, :r] / np.sqrt(pos[:r])
        return self

    def transform(
        self,
        N: np.ndarray,
        M1: np.ndarray,
        M2: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        Ns = _apply_scaler(N, self._sc_n, self._s_n)
        Ms = _apply_scaler(M1, self._sc_m, self._s_m)
        Kn_te = _cosine_similarity_matrix(Ns, self._N_tr)
        Km_te = _cosine_similarity_matrix(Ms, self._M_tr)
        K_te = 0.5 * Kn_te + 0.5 * Km_te
        row_mean = K_te.mean(axis=1, keepdims=True)
        K_te_c = K_te - row_mean - self._col_mean + self._grand_mean
        return K_te_c @ self._proj


class TensionSubstrateConstructor(BaseConstructor):
    """Genesis Stage-2 candidate Z = (G_Z, T_Z) or matched M1+M2 tension / ablations.

    - G_Z (k_G dims): consensus regularized canonical coordinates 0.5 * (U_A + U_B).
    - T_Z (k_T dims): unsupervised compression of explicit cross-source disagreement:
        (1) canonical coboundary discrepancy U_A - U_B,
        (2) orthogonal residual R_A = A - ridge(B -> A),
        (3) orthogonal residual R_B = B - ridge(A -> B),
        (4) local relational discrepancy d_A(x, anchors) - d_B(x, anchors).
    Variants:
      - variant='full': Z = [G_Z, T_Z] (default Genesis Z_Tension)
      - variant='gated': Z = [G_Z, T_Z_gated] using strictly train-only 3-fold OOF
        cross-view R^2 and canonical-correlation gates (zero target access)
      - variant='G_only': G_Z with full capacity c
      - variant='shuffled_T': G_Z paired with row-permuted T_Z (negative control)
      - pair='M1M2': runs exact same Z_Tension on (M1, M2) as dual-machine control
    """

    def __init__(
        self,
        capacity: int,
        variant: str = "full",
        pair: str = "NM1",
        reg: float = 0.25,
        n_anchors: int = 48,
        seed: int = 42,
        fit_full_blocks: bool = False,
    ):
        super().__init__(capacity, seed=seed)
        if variant not in ("full", "G_only", "shuffled_T", "gated"):
            raise ValueError(f"Invalid variant: {variant}")
        if pair not in ("NM1", "M1M2"):
            raise ValueError(f"Invalid pair: {pair}")
        self.variant = variant
        self.pair = pair
        self.reg = reg
        self.n_anchors = n_anchors
        self.fit_full_blocks = bool(fit_full_blocks)
        self.requires_m2 = pair == "M1M2"
        self.gate_diagnostics_: Optional[Dict[str, float]] = None
        if pair == "M1M2":
            self.name = "Z_Tension_Gated_M1M2" if variant == "gated" else "Z_Tension_M1M2"
        elif variant == "full":
            self.name = "Z_Tension"
        elif variant == "gated":
            self.name = "Z_Tension_Gated"
        elif variant == "G_only":
            self.name = "Z_G_only"
        else:
            self.name = "Z_Tension_Shuffled"

    def _fit_oof_gates(
        self,
        As: np.ndarray,
        Bs: np.ndarray,
        k_cca: int,
        k_cob: int,
    ) -> Tuple[np.ndarray, List[float], Dict[str, float]]:
        """Estimate unsupervised block reliability gates via train-only 3-fold CV."""
        n = As.shape[0]
        n_splits = min(3, max(2, n // 4))
        if n < 6:
            w_cob = np.zeros(k_cob, dtype=np.float64)
            diag = {
                "r2_oof_b2a": 0.0,
                "r2_oof_a2b": 0.0,
                "w_res_a": 0.0,
                "w_res_b": 0.0,
                "mean_c_oof_top4": 0.0,
                "w_cob_block": 0.0,
            }
            return w_cob, [0.0, 0.0, 0.0, 1.0], diag

        kf = KFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
        sse_b2a = 0.0
        sst_a = 0.0
        sse_a2b = 0.0
        sst_b = 0.0
        c_oof_folds: List[np.ndarray] = []

        for i_tr, i_val in kf.split(As):
            A_itr, A_ival = As[i_tr], As[i_val]
            B_itr, B_ival = Bs[i_tr], Bs[i_val]

            rb2a = fit_fast_ridge_loocv(B_itr, A_itr, alphas=ALPHAS)
            ra2b = fit_fast_ridge_loocv(A_itr, B_itr, alphas=ALPHAS)
            pred_a = predict_fast_ridge(B_ival, rb2a)
            pred_b = predict_fast_ridge(A_ival, ra2b)

            mu_a = A_itr.mean(axis=0, keepdims=True)
            mu_b = B_itr.mean(axis=0, keepdims=True)
            sse_b2a += float(np.sum((A_ival - pred_a) ** 2))
            sst_a += float(np.sum((A_ival - mu_a) ** 2))
            sse_a2b += float(np.sum((B_ival - pred_b) ** 2))
            sst_b += float(np.sum((B_ival - mu_b) ** 2))

            mx, my, Wx, Wy, _ = _fit_rcca(A_itr, B_itr, k_cca, reg=self.reg)
            ua_v = (A_ival - mx) @ Wx
            ub_v = (B_ival - my) @ Wy
            corrs_f = np.zeros(k_cob, dtype=np.float64)
            for j in range(k_cob):
                xj = ua_v[:, j] - ua_v[:, j].mean()
                yj = ub_v[:, j] - ub_v[:, j].mean()
                denom = float(np.linalg.norm(xj) * np.linalg.norm(yj))
                if denom > 1e-12:
                    corrs_f[j] = float(np.dot(xj, yj) / denom)
            c_oof_folds.append(corrs_f)

        r2_oof_b2a = 1.0 - sse_b2a / max(sst_a, 1e-12)
        r2_oof_a2b = 1.0 - sse_a2b / max(sst_b, 1e-12)
        w_res_a = float(np.clip(r2_oof_b2a / (r2_oof_b2a + 0.05), 0.0, 1.0)) if r2_oof_b2a > 0.0 else 0.0
        w_res_b = float(np.clip(r2_oof_a2b / (r2_oof_a2b + 0.05), 0.0, 1.0)) if r2_oof_a2b > 0.0 else 0.0

        c_oof = np.clip(np.mean(c_oof_folds, axis=0), 0.0, 1.0)
        w_cob_oof = np.sqrt(np.maximum(0.0, c_oof) * np.maximum(0.0, 1.0 - c_oof)) / np.sqrt(
            2.0 * np.maximum(1.0 - c_oof, 0.05)
        )
        mean_c_top4 = float(np.mean(c_oof[: min(4, k_cob)])) if k_cob > 0 else 0.0
        w_cob_block = 1.0 if mean_c_top4 > 0.05 else 0.0

        diag = {
            "r2_oof_b2a": float(r2_oof_b2a),
            "r2_oof_a2b": float(r2_oof_a2b),
            "w_res_a": w_res_a,
            "w_res_b": w_res_b,
            "mean_c_oof_top4": mean_c_top4,
            "w_cob_block": w_cob_block,
        }
        return w_cob_oof, [w_cob_block, w_res_a, w_res_b, 1.0], diag

    def _compute_raw_tension(
        self,
        As: np.ndarray,
        Bs: np.ndarray,
        ua: np.ndarray,
        ub: np.ndarray,
        fit: bool,
    ) -> np.ndarray:
        k_cob = min(32, ua.shape[1])
        if self.variant == "gated" and self._w_cob_oof is not None:
            cob_weights = self._w_cob_oof[:k_cob]
        else:
            corrs = self._corrs[:k_cob]
            w_cob = np.sqrt(
                np.maximum(0.0, corrs) * np.maximum(0.0, 1.0 - corrs)
            )
            denom = np.sqrt(2.0 * np.maximum(1.0 - corrs, 0.05))
            cob_weights = w_cob / denom
        coboundary = (ua[:, :k_cob] - ub[:, :k_cob]) * cob_weights[None, :]

        if fit:
            self._r_b_to_a = fit_fast_ridge_loocv(Bs, As, alphas=ALPHAS)
            self._r_a_to_b = fit_fast_ridge_loocv(As, Bs, alphas=ALPHAS)
        res_a = As - predict_fast_ridge(Bs, self._r_b_to_a)
        res_b = Bs - predict_fast_ridge(As, self._r_a_to_b)

        rel_diff = _pairwise_sqdist(As, self._anchors_a) - _pairwise_sqdist(
            Bs, self._anchors_b
        )

        blocks = [coboundary, res_a, res_b, rel_diff]
        bw = self._block_weights if self.variant == "gated" else [1.0, 1.0, 1.0, 1.0]
        if fit:
            self._block_scales: List[Tuple[np.ndarray, float]] = []
            scaled_blocks = []
            for blk, weight in zip(blocks, bw):
                blk_mean, scale, norm_blk = _fit_spectral_block(blk)
                self._block_scales.append((blk_mean, scale))
                scaled_blocks.append(norm_blk * weight)
            return np.hstack(scaled_blocks)
        else:
            scaled_blocks = [
                _apply_spectral_block(blk, blk_mean, scale) * weight
                for blk, (blk_mean, scale), weight in zip(blocks, self._block_scales, bw)
            ]
            return np.hstack(scaled_blocks)

    def fit(
        self,
        N_tr: np.ndarray,
        M1_tr: np.ndarray,
        M2_tr: Optional[np.ndarray] = None,
    ) -> "TensionSubstrateConstructor":
        A_tr = M1_tr if self.pair == "M1M2" else N_tr
        B_tr = M2_tr if self.pair == "M1M2" else M1_tr
        if B_tr is None:
            raise ValueError(f"{self.name} requires second view.")

        self._sc_a, self._s_a, As = _fit_scaler_and_scale(A_tr)
        self._sc_b, self._s_b, Bs = _fit_scaler_and_scale(B_tr)

        if self.variant == "G_only" or self.capacity <= 1:
            self._k_G = self.capacity
            self._k_T = 0
        elif self.fit_full_blocks:
            self._k_G = self.capacity
            self._k_T = self.capacity
        else:
            self._k_G = max(1, self.capacity // 2)
            self._k_T = self.capacity - self._k_G

        # Use slightly richer canonical basis when compressing T_Z coboundary
        k_cca = max(self._k_G, min(32, A_tr.shape[1], B_tr.shape[1]))
        self._mx, self._my, self._Wx, self._Wy, self._corrs = _fit_rcca(
            As, Bs, k_cca, reg=self.reg
        )
        ua = (As - self._mx) @ self._Wx
        ub = (Bs - self._my) @ self._Wy

        self._w_cob_oof: Optional[np.ndarray] = None
        self._block_weights: List[float] = [1.0, 1.0, 1.0, 1.0]
        if self._k_T > 0:
            if self.variant == "gated":
                k_cob = min(32, ua.shape[1])
                self._w_cob_oof, self._block_weights, self.gate_diagnostics_ = (
                    self._fit_oof_gates(As, Bs, k_cca=k_cca, k_cob=k_cob)
                )
            rng = np.random.default_rng(self.seed)
            n_anc = min(self.n_anchors, As.shape[0])
            anc_idx = rng.choice(As.shape[0], size=n_anc, replace=False)
            self._anchors_a = As[anc_idx]
            self._anchors_b = Bs[anc_idx]
            T_raw = self._compute_raw_tension(As, Bs, ua, ub, fit=True)
            self._t_mean, self._t_V = _fit_pca_proj(T_raw, self._k_T)
        return self

    def transform(
        self,
        N: np.ndarray,
        M1: np.ndarray,
        M2: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        A = M1 if self.pair == "M1M2" else N
        B = M2 if self.pair == "M1M2" else M1
        if B is None:
            raise ValueError(f"{self.name} requires second view.")

        As = _apply_scaler(A, self._sc_a, self._s_a)
        Bs = _apply_scaler(B, self._sc_b, self._s_b)
        ua = (As - self._mx) @ self._Wx
        ub = (Bs - self._my) @ self._Wy

        G = 0.5 * (ua[:, : self._k_G] + ub[:, : self._k_G])
        if self._k_T == 0:
            return G

        T_raw = self._compute_raw_tension(As, Bs, ua, ub, fit=False)
        T = _apply_pca_proj(T_raw, self._t_mean, self._t_V)
        if self.variant == "shuffled_T":
            rng = np.random.default_rng(self.seed + 991)
            perm = rng.permutation(T.shape[0])
            T = T[perm]
        return np.hstack([G, T])

    def slice_representation(self, Z: np.ndarray, c: int) -> np.ndarray:
        """Slice `[G_full, T_full]` cleanly down to balanced capacity `c = k_G + k_T`."""
        if self.variant == "G_only" or not self.fit_full_blocks:
            return Z[:, :c]
        k_G = 1 if c <= 1 else max(1, c // 2)
        k_T = c - k_G
        G_part = Z[:, :k_G]
        T_part = Z[:, self._k_G : self._k_G + k_T]
        return np.hstack([G_part, T_part])


class LocalGateNullConstructor(BaseConstructor):
    """Matched localized mixture-of-experts null (selects locally between U_N and U_M1 without tension)."""

    name = "Z_LocalGate_Null"

    def __init__(self, capacity: int, reg: float = 0.25, temp: float = 1.0, seed: int = 42):
        super().__init__(capacity, seed=seed)
        self.reg = reg
        self.temp = temp

    def fit(
        self,
        N_tr: np.ndarray,
        M1_tr: np.ndarray,
        M2_tr: Optional[np.ndarray] = None,
    ) -> "LocalGateNullConstructor":
        self._sc_n, self._s_n, Ns = _fit_scaler_and_scale(N_tr)
        self._sc_m, self._s_m, Ms = _fit_scaler_and_scale(M1_tr)
        self._mx, self._my, self._Wx, self._Wy, _ = _fit_rcca(
            Ns, Ms, self.capacity, reg=self.reg
        )
        # Estimate local neighborhood density proxy per view from train k-NN similarity
        Kn = _cosine_similarity_matrix(Ns, Ns)
        Km = _cosine_similarity_matrix(Ms, Ms)
        k = min(10, max(2, Ns.shape[0] // 20))
        self._N_tr = Ns
        self._M_tr = Ms
        self._k = k
        self._n_dens_ref = np.sort(Kn, axis=1)[:, -k:].mean()
        self._m_dens_ref = np.sort(Km, axis=1)[:, -k:].mean()
        return self

    def transform(
        self,
        N: np.ndarray,
        M1: np.ndarray,
        M2: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        Ns = _apply_scaler(N, self._sc_n, self._s_n)
        Ms = _apply_scaler(M1, self._sc_m, self._s_m)
        un = (Ns - self._mx) @ self._Wx
        um = (Ms - self._my) @ self._Wy

        Kn = _cosine_similarity_matrix(Ns, self._N_tr)
        Km = _cosine_similarity_matrix(Ms, self._M_tr)
        dn = np.sort(Kn, axis=1)[:, -self._k :].mean(axis=1, keepdims=True) - self._n_dens_ref
        dm = np.sort(Km, axis=1)[:, -self._k :].mean(axis=1, keepdims=True) - self._m_dens_ref
        logits = np.clip((dn - dm) / max(self.temp, 1e-3), -10.0, 10.0)
        w = 1.0 / (1.0 + np.exp(-logits))
        return w * un + (1.0 - w) * um


def build_constructor_suite(
    capacity: int,
    include_m2: bool = True,
    seed: int = 42,
    fit_full_blocks: bool = False,
    include_gated: bool = False,
) -> List[BaseConstructor]:
    """Return the pre-registered suite of constructors + all 5 mandatory controls + ablations."""
    suite: List[BaseConstructor] = [
        SingleViewConstructor(capacity, which="N", seed=seed),
        SingleViewConstructor(capacity, which="M1", seed=seed),
        ConsensusCCAConstructor(capacity, seed=seed),
        ConsensusBarycenterConstructor(capacity, seed=seed),
        ConcatConstructor(capacity, mode="NM1", seed=seed),
        TensionSubstrateConstructor(capacity, variant="G_only", pair="NM1", seed=seed, fit_full_blocks=fit_full_blocks),
        TensionSubstrateConstructor(capacity, variant="shuffled_T", pair="NM1", seed=seed, fit_full_blocks=fit_full_blocks),
        LocalGateNullConstructor(capacity, seed=seed),
        TensionSubstrateConstructor(capacity, variant="full", pair="NM1", seed=seed, fit_full_blocks=fit_full_blocks),
    ]
    if include_gated:
        suite.append(
            TensionSubstrateConstructor(
                capacity,
                variant="gated",
                pair="NM1",
                seed=seed,
                fit_full_blocks=fit_full_blocks,
            )
        )
    if include_m2:
        suite.extend(
            [
                ConcatConstructor(capacity, mode="M1M2", seed=seed),
                TensionSubstrateConstructor(capacity, variant="full", pair="M1M2", seed=seed, fit_full_blocks=fit_full_blocks),
            ]
        )
    return suite
