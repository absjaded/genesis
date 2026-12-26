"""Exact finite-sample spectral RSA diagnostics on the complete graph K_n.

Implements:
- Centered midranks and exact tie-deficit fraction delta_S = sum(t_k^3 - t_k) / (M(M^2-1)).
- Normalized vertex-hubness energy eta(x) = ||M_inc x||_2^2 / ((n - 2) ||x||_2^2) in [0, 1].
- Cross-source vertex row-sum alignment (finite-sample proxy for sign/strength of kappa_g).
- Exact category-partition covariance gap v_1 - v_2 and balanced ceiling K(n).
- Subsample Spearman RSA drift and Partial RSA balanced vs. unbalanced phase transition audit.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import rankdata


def pairwise_distance_vector(X: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    """Return the upper-triangular pairwise dissimilarity vector of shape (M,)."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 4:
        raise ValueError(f"Expected 2D array with n >= 4 rows, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input features contain non-finite values")
    if metric == "cosine":
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        arr_n = arr / norms
        vec = pdist(arr_n, metric="cosine")
    elif metric == "euclidean":
        vec = pdist(arr, metric="euclidean")
    else:
        raise ValueError(f"Unsupported metric: {metric!r} (expected 'euclidean' or 'cosine')")
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def centered_midranks(rdm_vec: np.ndarray) -> Tuple[np.ndarray, float]:
    """Convert an upper-triangular dissimilarity vector (M,) to centered midranks and tie deficit.

    Returns (x, delta) where x_e = rk(e) - (M + 1) / 2 and
    delta = sum_k (t_k^3 - t_k) / (M * (M^2 - 1)) in [0, 1].
    """
    v = np.asarray(rdm_vec, dtype=np.float64).ravel()
    M = v.size
    if M < 2:
        raise ValueError(f"Need at least M >= 2 pairs, got {M}")
    ranks = rankdata(v, method="average")
    x = ranks - 0.5 * (M + 1.0)
    _, counts = np.unique(v, return_counts=True)
    tie_num = float(np.sum(counts.astype(np.float64) ** 3 - counts.astype(np.float64)))
    delta = tie_num / float(M * (M * M - 1))
    return x, float(delta)


def vertex_row_sums(x: np.ndarray, n: int) -> np.ndarray:
    """Compute (M_inc x)_i = sum_{j != i} x_{i,j} for upper-triangular edge vector x of length C(n,2)."""
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    expected_m = n * (n - 1) // 2
    if x_arr.size != expected_m:
        raise ValueError(f"Expected edge vector of length {expected_m} for n={n}, got {x_arr.size}")
    iu0, iu1 = np.triu_indices(n, k=1)
    s = np.zeros(n, dtype=np.float64)
    np.add.at(s, iu0, x_arr)
    np.add.at(s, iu1, x_arr)
    return s


def vertex_hubness_energy(x: np.ndarray, n: int) -> float:
    """Compute normalized vertex-hubness energy eta(x) = ||M_inc x||_2^2 / ((n - 2) ||x||_2^2)."""
    if n < 4:
        raise ValueError(f"Need n >= 4 for vertex_hubness_energy, got {n}")
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    norm2 = float(np.dot(x_arr, x_arr))
    if norm2 <= 0.0:
        return 0.0
    s = vertex_row_sums(x_arr, n)
    s_norm2 = float(np.dot(s, s))
    return float(s_norm2 / ((n - 2.0) * norm2))


def row_sum_alignment(x: np.ndarray, y: np.ndarray, n: int) -> float:
    """Pearson correlation between vertex row sums s(x) and s(y) (finite-sample kappa_g proxy)."""
    sx = vertex_row_sums(x, n)
    sy = vertex_row_sums(y, n)
    sx = sx - sx.mean()
    sy = sy - sy.mean()
    denom = float(np.linalg.norm(sx) * np.linalg.norm(sy))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(sx, sy) / denom)


def partition_covariance_gap(class_counts: Sequence[int]) -> Dict[str, float]:
    """Exact second-order pair covariances and balanced/general K(n) for a C-class partition."""
    counts = np.asarray([int(c) for c in class_counts], dtype=np.float64)
    if counts.size < 2 or np.any(counts < 1):
        raise ValueError("Need at least C >= 2 classes with count >= 1 each")
    n = float(np.sum(counts))
    if n < 4 or np.max(counts) < 2:
        raise ValueError("Need n >= 4 and max_c n_c >= 2")
    M = 0.5 * n * (n - 1.0)
    S2 = float(np.sum(counts * (counts - 1.0)))
    S3 = float(np.sum(counts * (counts - 1.0) * (counts - 2.0)))
    p2 = S2 / (n * (n - 1.0))
    p3 = S3 / (n * (n - 1.0) * (n - 2.0))
    p22 = (S2 * S2 - 4.0 * S3 - 2.0 * S2) / (n * (n - 1.0) * (n - 2.0) * (n - 3.0))
    v0 = p2 * (1.0 - p2)
    v1 = p3 - p2 * p2
    v2 = p22 - p2 * p2
    K_n = (v0 - 2.0 * v1 + v2) / (M * v0)
    alphas = counts / n
    mu_alpha = float(np.sum(alphas ** 2))
    var_alpha = float(np.sum(alphas ** 3) - mu_alpha ** 2)
    return {
        "n": int(n),
        "C": int(counts.size),
        "counts": [int(c) for c in counts],
        "p2": float(p2),
        "p3": float(p3),
        "p22": float(p22),
        "v0": float(v0),
        "v1": float(v1),
        "v2": float(v2),
        "v1_minus_v2": float(v1 - v2),
        "K_n": float(K_n),
        "bound_3K": float(3.0 * K_n),
        "mu_alpha": mu_alpha,
        "var_alpha": var_alpha,
    }


def _partial_corr_from_unit(x_hat: np.ndarray, y_hat: np.ndarray, r: float, z_hat: np.ndarray) -> Tuple[float, float, float]:
    a = float(np.dot(x_hat, z_hat))
    b = float(np.dot(y_hat, z_hat))
    if abs(a) >= 1.0 - 1e-12 or abs(b) >= 1.0 - 1e-12:
        return 0.0, a, b
    r_part = (r - a * b) / float(np.sqrt((1.0 - a * a) * (1.0 - b * b)))
    return float(r_part), a, b


def _sample_partition_energy(
    x_hat: np.ndarray,
    y_hat: np.ndarray,
    r: float,
    n: int,
    class_counts: Sequence[int],
    n_perms: int,
    rng: np.random.Generator,
) -> Dict[str, float]:
    base_labels = np.concatenate([np.full(int(c), idx, dtype=np.int64) for idx, c in enumerate(class_counts)])
    iu0, iu1 = np.triu_indices(n, k=1)
    a2_vals = np.empty(n_perms, dtype=np.float64)
    b2_vals = np.empty(n_perms, dtype=np.float64)
    abs_diffs = np.empty(n_perms, dtype=np.float64)
    signed_parts = np.empty(n_perms, dtype=np.float64)

    stats = partition_covariance_gap(class_counts)
    p2 = stats["p2"]
    z_norm = float(np.sqrt((n * (n - 1) // 2) * stats["v0"]))

    for k in range(n_perms):
        perm_labels = rng.permutation(base_labels)
        z = (perm_labels[iu0] == perm_labels[iu1]).astype(np.float64) - p2
        z_hat = z / z_norm
        rp, a, b = _partial_corr_from_unit(x_hat, y_hat, r, z_hat)
        a2_vals[k] = a * a
        b2_vals[k] = b * b
        abs_diffs[k] = abs(rp - r)
        signed_parts[k] = rp

    return {
        "mean_a2": float(np.mean(a2_vals)),
        "mean_b2": float(np.mean(b2_vals)),
        "mean_abs_diff": float(np.mean(abs_diffs)),
        "abs_mean_diff": float(abs(float(np.mean(signed_parts)) - r)),
        "theoretical_K_n": stats["K_n"],
        "theoretical_3K": stats["bound_3K"],
        "v1_minus_v2": stats["v1_minus_v2"],
        "var_alpha": stats["var_alpha"],
        "class_counts": list(stats["counts"]),
    }


def _make_balanced_and_unbalanced_counts(n: int, n_classes: int = 8) -> Tuple[List[int], List[int]]:
    if n < 2 * n_classes:
        raise ValueError(f"Need n >= {2 * n_classes} for {n_classes} balanced classes")
    m = n // n_classes
    bal = [m] * n_classes
    rem = n - m * n_classes
    for i in range(rem):
        bal[i] += 1
    # Strongly unbalanced profile: 60% in class 0, remainder split across remaining classes
    c0 = max(2, int(round(0.60 * n)))
    rest = n - c0
    min_per_other = 1
    if rest < (n_classes - 1) * min_per_other:
        c0 = n - (n_classes - 1)
        rest = n_classes - 1
    q, r = divmod(rest, n_classes - 1)
    unbal = [c0] + [q + (1 if i < r else 0) for i in range(n_classes - 1)]
    return bal, unbal


def audit_spectral_rsa(
    X_feat: np.ndarray,
    Y_feat: np.ndarray,
    labels: Optional[np.ndarray] = None,
    metric_x: str = "euclidean",
    metric_y: str = "euclidean",
    sample_sizes: Optional[Sequence[int]] = None,
    n_classes: int = 8,
    n_subsamples: int = 20,
    n_perms: int = 80,
    seed: int = 42,
) -> Dict[str, object]:
    """Run live spectral RSA audit (eta(x), row-sum kappa_g proxy, drift, and v1-v2 transition)."""
    X = np.asarray(X_feat, dtype=np.float64)
    Y = np.asarray(Y_feat, dtype=np.float64)
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"Row mismatch: X={X.shape}, Y={Y.shape}")
    n_total = X.shape[0]
    rng = np.random.default_rng(seed)

    # Full-sample spectral RSA diagnostics
    vx = pairwise_distance_vector(X, metric=metric_x)
    vy = pairwise_distance_vector(Y, metric=metric_y)
    x_rank, delta_x = centered_midranks(vx)
    y_rank, delta_y = centered_midranks(vy)
    x_hat = x_rank / float(np.linalg.norm(x_rank))
    y_hat = y_rank / float(np.linalg.norm(y_rank))
    full_rsa = float(np.dot(x_hat, y_hat))
    eta_x = vertex_hubness_energy(x_rank, n_total)
    eta_y = vertex_hubness_energy(y_rank, n_total)
    kappa_proxy = row_sum_alignment(x_rank, y_rank, n_total)

    if sample_sizes is None:
        raw_sizes = [32, 64, 128, 256, n_total]
        sizes = sorted({s for s in raw_sizes if 2 * n_classes <= s <= n_total})
    else:
        sizes = sorted({int(s) for s in sample_sizes if 2 * n_classes <= int(s) <= n_total})

    # If real labels are supplied, also report the actual label partition covariance gap
    real_partition = None
    if labels is not None:
        _, cnts = np.unique(np.asarray(labels), return_counts=True)
        if cnts.size >= 2 and int(np.max(cnts)) >= 2:
            real_partition = partition_covariance_gap(cnts.tolist())

    subsample_curve = []
    for n in sizes:
        # Use exact multiple of n_classes when possible for exact balanced v1 < v2
        n_bal = (n // n_classes) * n_classes
        bal_counts, unbal_counts = _make_balanced_and_unbalanced_counts(n_bal, n_classes=n_classes)
        rsas = []
        bal_a2, bal_b2, bal_diff, bal_abs_mean = [], [], [], []
        unb_a2, unb_b2, unb_diff, unb_abs_mean = [], [], [], []
        sub_etas_x = []
        sub_etas_y = []
        for _ in range(n_subsamples):
            idx = rng.choice(n_total, size=n_bal, replace=False)
            svx = pairwise_distance_vector(X[idx], metric=metric_x)
            svy = pairwise_distance_vector(Y[idx], metric=metric_y)
            sx, _ = centered_midranks(svx)
            sy, _ = centered_midranks(svy)
            nx = float(np.linalg.norm(sx))
            ny = float(np.linalg.norm(sy))
            if nx <= 1e-12 or ny <= 1e-12:
                continue
            sx_h = sx / nx
            sy_h = sy / ny
            r_s = float(np.dot(sx_h, sy_h))
            rsas.append(r_s)
            sub_etas_x.append(vertex_hubness_energy(sx, n_bal))
            sub_etas_y.append(vertex_hubness_energy(sy, n_bal))
            b_res = _sample_partition_energy(sx_h, sy_h, r_s, n_bal, bal_counts, n_perms, rng)
            u_res = _sample_partition_energy(sx_h, sy_h, r_s, n_bal, unbal_counts, n_perms, rng)
            bal_a2.append(b_res["mean_a2"])
            bal_b2.append(b_res["mean_b2"])
            bal_diff.append(b_res["mean_abs_diff"])
            bal_abs_mean.append(b_res["abs_mean_diff"])
            unb_a2.append(u_res["mean_a2"])
            unb_b2.append(u_res["mean_b2"])
            unb_diff.append(u_res["mean_abs_diff"])
            unb_abs_mean.append(u_res["abs_mean_diff"])

        b_stats = partition_covariance_gap(bal_counts)
        u_stats = partition_covariance_gap(unbal_counts)
        subsample_curve.append(
            {
                "n": int(n_bal),
                "mean_rsa": float(np.mean(rsas)),
                "rsa_minus_full": float(np.mean(rsas) - full_rsa),
                "mean_eta_x": float(np.mean(sub_etas_x)),
                "mean_eta_y": float(np.mean(sub_etas_y)),
                "balanced": {
                    "v1_minus_v2": b_stats["v1_minus_v2"],
                    "K_n": b_stats["K_n"],
                    "bound_3K": b_stats["bound_3K"],
                    "mean_a2": float(np.mean(bal_a2)),
                    "mean_b2": float(np.mean(bal_b2)),
                    "mean_abs_diff": float(np.mean(bal_diff)),
                    "abs_mean_diff": float(np.mean(bal_abs_mean)),
                    "within_K_n": bool(float(np.mean(bal_a2)) <= b_stats["K_n"] + 1e-12),
                    "within_K_n_y": bool(float(np.mean(bal_b2)) <= b_stats["K_n"] + 1e-12),
                },
                "unbalanced": {
                    "v1_minus_v2": u_stats["v1_minus_v2"],
                    "K_n": u_stats["K_n"],
                    "mean_a2": float(np.mean(unb_a2)),
                    "mean_b2": float(np.mean(unb_b2)),
                    "mean_abs_diff": float(np.mean(unb_diff)),
                    "abs_mean_diff": float(np.mean(unb_abs_mean)),
                    "ratio_vs_balanced_a2": float(
                        np.mean(unb_a2) / max(float(np.mean(bal_a2)), 1e-15)
                    ),
                    "ratio_vs_balanced_b2": float(
                        np.mean(unb_b2) / max(float(np.mean(bal_b2)), 1e-15)
                    ),
                },
            }
        )

    return {
        "n_total": int(n_total),
        "full_rsa": full_rsa,
        "eta_x": eta_x,
        "eta_y": eta_y,
        "row_sum_alignment_kappa_proxy": kappa_proxy,
        "delta_x": delta_x,
        "delta_y": delta_y,
        "real_label_partition": real_partition,
        "subsample_curve": subsample_curve,
    }
