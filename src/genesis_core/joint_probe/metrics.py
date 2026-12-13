"""Graded concordance metrics and bounded-capacity evaluation suites."""

from __future__ import annotations

from typing import Dict, Iterable, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import r2_score


ALPHAS = np.logspace(-2, 4, 13)


def fit_fast_ridge_loocv(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    alphas: np.ndarray = ALPHAS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact closed-form multi-target Ridge with vectorized Hat-matrix LOOCV via thin SVD.

    Returns (X_mean, Y_mean, W) such that prediction on X is `(X - X_mean) @ W + Y_mean`.
    """
    mx = X_tr.mean(axis=0, keepdims=True)
    my = Y_tr.mean(axis=0, keepdims=True)
    Xc = X_tr - mx
    Yc = Y_tr - my
    if Xc.shape[1] == 0:
        return mx, my, np.zeros((0, Y_tr.shape[1]), dtype=np.float64)

    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    s2 = s**2
    U2 = U**2
    UtY = U.T @ Yc

    best_alpha = float(alphas[0])
    best_mse = np.inf
    for a in alphas:
        shrink = s2 / (s2 + float(a))
        h = np.clip(U2 @ shrink, 0.0, 1.0 - 1e-7)
        Y_hat = U @ (shrink[:, None] * UtY)
        resid = (Yc - Y_hat) / (1.0 - h[:, None])
        mse = float(np.mean(resid**2))
        if mse < best_mse:
            best_mse = mse
            best_alpha = float(a)

    inv_filt = s / (s2 + best_alpha)
    W = Vt.T @ (inv_filt[:, None] * UtY)
    return mx, my, W


def predict_fast_ridge(
    X: np.ndarray,
    model: Tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    mx, my, W = model
    if W.shape[0] == 0:
        return np.repeat(my, X.shape[0], axis=0)
    return (X - mx) @ W + my


def effective_rank(X: np.ndarray) -> float:
    """Roy & Vetterli spectral effective rank: exp(entropy of normalized singular values)."""
    if X.shape[1] == 0:
        return 0.0
    Xc = X - X.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(Xc, full_matrices=False)
    s = s[s > 1e-12]
    if len(s) == 0:
        return 0.0
    p = s / s.sum()
    ent = -np.sum(p * np.log(p))
    return float(np.exp(ent))


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Centered linear Centered Kernel Alignment (Kornblith et al., 2019)."""
    if X.shape[1] == 0 or Y.shape[1] == 0:
        return 0.0
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    hsic_xy = np.linalg.norm(Xc.T @ Yc, ord="fro") ** 2
    hsic_xx = np.linalg.norm(Xc.T @ Xc, ord="fro")
    hsic_yy = np.linalg.norm(Yc.T @ Yc, ord="fro")
    denom = hsic_xx * hsic_yy
    if denom <= 1e-12:
        return 0.0
    return float(hsic_xy / denom)


def _cosine_rdm_upper(X: np.ndarray) -> np.ndarray:
    norms = np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    Xn = X / norms
    sim = np.clip(Xn @ Xn.T, -1.0, 1.0)
    iu = np.triu_indices(X.shape[0], k=1)
    return 1.0 - sim[iu]


def rdm_spearman(X: np.ndarray, Y: np.ndarray) -> float:
    """Spearman rank correlation between upper-triangular cosine RDMs."""
    if X.shape[1] == 0 or Y.shape[1] == 0 or X.shape[0] < 3:
        return 0.0
    rx = _cosine_rdm_upper(X)
    ry = _cosine_rdm_upper(Y)
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return 0.0
    rho, _ = spearmanr(rx, ry)
    return 0.0 if np.isnan(rho) else float(rho)


def knn_jaccard(X: np.ndarray, Y: np.ndarray, k: int = 15) -> float:
    """Mean per-sample k-NN neighborhood Jaccard overlap."""
    n = X.shape[0]
    k_eff = min(k, max(1, n - 1))
    if X.shape[1] == 0 or Y.shape[1] == 0 or n <= 2:
        return 0.0

    def topk_neighbors(A: np.ndarray) -> np.ndarray:
        norms = np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-8)
        An = A / norms
        sim = An @ An.T
        np.fill_diagonal(sim, -np.inf)
        return np.argsort(sim, axis=1)[:, -k_eff:]

    nx = topk_neighbors(X)
    ny = topk_neighbors(Y)
    jaccards = []
    for i in range(n):
        sx = set(nx[i].tolist())
        sy = set(ny[i].tolist())
        jaccards.append(len(sx & sy) / float(len(sx | sy)))
    return float(np.mean(jaccards))


def predictive_concordance(
    Z_tr: np.ndarray,
    Z_te: np.ndarray,
    Target_tr: np.ndarray,
    Target_te: np.ndarray,
) -> float:
    """Held-out linear ridge R^2 predicting Target from Z (inner-CV alpha on train only)."""
    if Z_tr.shape[1] == 0:
        return 0.0
    model = fit_fast_ridge_loocv(Z_tr, Target_tr, alphas=ALPHAS)
    pred = predict_fast_ridge(Z_te, model)
    return float(r2_score(Target_te, pred, multioutput="variance_weighted"))


def evaluate_regression_readout(
    Z_tr: np.ndarray,
    Z_te: np.ndarray,
    Y_tr: np.ndarray,
    Y_te: np.ndarray,
) -> Dict[str, float]:
    """Bounded linear ridge readout trained strictly on Z_tr -> Y_tr, evaluated on held-out Z_te -> Y_te."""
    if Z_tr.shape[1] == 0:
        return {"r2": 0.0, "pearson_r": 0.0, "rdm_spearman": 0.0, "pred": np.zeros_like(Y_te)}
    model = fit_fast_ridge_loocv(Z_tr, Y_tr, alphas=ALPHAS)
    pred = predict_fast_ridge(Z_te, model)
    r2 = float(r2_score(Y_te, pred, multioutput="variance_weighted"))

    # Mean target-wise Pearson r
    rs = []
    for j in range(Y_te.shape[1]):
        yt = Y_te[:, j]
        yp = pred[:, j]
        if np.std(yt) > 1e-12 and np.std(yp) > 1e-12:
            rs.append(float(np.corrcoef(yt, yp)[0, 1]))
    mean_r = float(np.mean(rs)) if rs else 0.0
    rho_rdm = rdm_spearman(pred, Y_te)
    return {
        "r2": r2,
        "pearson_r": mean_r,
        "rdm_spearman": rho_rdm,
        "pred": pred,
    }


def triplet_odd_one_out_accuracy(
    emb: np.ndarray,
    triplets_local: np.ndarray,
    similarity: str = "dot",
) -> Tuple[float, np.ndarray]:
    """Evaluate zero-shot odd-one-out accuracy for an embedding on local 0-indexed triplets.

    Triplet convention (THINGS): `[a, b, odd_one_out]` where `(a, b)` are the chosen similar pair,
    so the model predicts `(a, b)` iff `sim(a, b) > max(sim(a, c), sim(b, c))`.
    Returns (mean_accuracy, per_triplet_correct_float_array).
    """
    if len(triplets_local) == 0 or emb.shape[1] == 0:
        return 1.0 / 3.0, np.zeros(len(triplets_local), dtype=np.float64)
    X = emb
    if similarity == "cosine":
        norms = np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
        X = X / norms
    S = X @ X.T
    a = triplets_local[:, 0]
    b = triplets_local[:, 1]
    c = triplets_local[:, 2]
    s_ab = S[a, b]
    s_ac = S[a, c]
    s_bc = S[b, c]

    # Random tie-breaking is deterministic via small jitter or exact tie handling: count strict wins + 0.5/0.33 ties
    max_s = np.maximum(s_ab, np.maximum(s_ac, s_bc))
    n_ties = (s_ab == max_s).astype(np.float64) + (s_ac == max_s).astype(np.float64) + (s_bc == max_s).astype(np.float64)
    correct = np.where(s_ab == max_s, 1.0 / np.maximum(1.0, n_ties), 0.0)
    return float(np.mean(correct)), correct


def evaluate_graded_concordance(
    Z_tr: np.ndarray,
    Z_te: np.ndarray,
    N_tr: np.ndarray,
    N_te: np.ndarray,
    M1_tr: np.ndarray,
    M1_te: np.ndarray,
    Y_tr: np.ndarray,
    Y_te: np.ndarray,
) -> Dict[str, float]:
    """Compute the 4 graded concordance levels + effective rank cleanly."""
    reg_out = evaluate_regression_readout(Z_tr, Z_te, Y_tr, Y_te)
    return {
        "effective_rank": effective_rank(Z_te),
        "pred_conc_M1": predictive_concordance(Z_tr, Z_te, M1_tr, M1_te),
        "pred_conc_N": predictive_concordance(Z_tr, Z_te, N_tr, N_te),
        "rel_cka_M1": linear_cka(Z_te, M1_te),
        "rel_cka_N": linear_cka(Z_te, N_te),
        "rel_rdm_M1": rdm_spearman(Z_te, M1_te),
        "rel_rdm_N": rdm_spearman(Z_te, N_te),
        "rel_knn15_M1": knn_jaccard(Z_te, M1_te, k=15),
        "rel_knn15_N": knn_jaccard(Z_te, N_te, k=15),
        "func_r2": reg_out["r2"],
        "func_pearson_r": reg_out["pearson_r"],
        "func_rdm_spearman": reg_out["rdm_spearman"],
    }


def paired_bootstrap_diff(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap over units/items/seeds returning mean diff (A - B) and 95% CI."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    diff = a - b
    n = len(diff)
    if n == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_one_sided": 1.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    return {
        "mean": float(diff.mean()),
        "ci_low": float(np.percentile(boot_means, 2.5)),
        "ci_high": float(np.percentile(boot_means, 97.5)),
        "p_one_sided": float(np.mean(boot_means <= 0.0)),
    }


def aucc(capacities: Sequence[int], scores: Sequence[float]) -> float:
    """Area under bounded-interface capacity curve over log2(capacity), normalized to [0, 1] width."""
    c = np.asarray(capacities, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    if len(c) < 2:
        return float(s[0]) if len(s) == 1 else 0.0
    x = np.log2(c)
    order = np.argsort(x)
    x = x[order]
    s = s[order]
    width = max(float(x[-1] - x[0]), 1e-8)
    _trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(_trapz(s, x) / width)
