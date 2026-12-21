"""Linear algebra: covariance, PCA via SVD, and power iteration for the leading eigenpair."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def covariance(X: np.ndarray) -> np.ndarray:
    """Sample covariance (divide by n-1) of the rows of X, computed from centred data."""
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    if n < 2:
        raise ValueError("need at least two observations")
    Xc = X - X.mean(axis=0)
    return Xc.T @ Xc / (n - 1)


@dataclass(frozen=True)
class PCAResult:
    components: np.ndarray           # rows are principal axes, sorted by variance
    explained_variance_ratio: np.ndarray
    scores: np.ndarray               # projections of centred data
    mean: np.ndarray


def pca(X: np.ndarray, n_components: int | None = None) -> PCAResult:
    """PCA through the thin SVD of the centred data matrix (numerically stable)."""
    X = np.asarray(X, dtype=float)
    mean = X.mean(axis=0)
    Xc = X - mean
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = len(S) if n_components is None else min(n_components, len(S))
    total = float(np.sum(S ** 2))
    ratio = (S[:k] ** 2) / total
    components = Vt[:k]
    return PCAResult(components, ratio, Xc @ components.T, mean)


def power_iteration(
    A: np.ndarray, max_iter: int = 1000, tol: float = 1e-10, seed: int = 0
) -> tuple[float, np.ndarray, int]:
    """Dominant eigenvalue and eigenvector of a symmetric matrix.

    Returns (eigenvalue, unit eigenvector, iterations). Converges to the eigenvalue
    of largest magnitude; for a positive semi-definite correlation matrix that is the
    market-mode eigenvalue.
    """
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be square")
    if not np.allclose(A, A.T, atol=1e-10):
        raise ValueError("A must be symmetric")
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(A.shape[0])
    v /= np.linalg.norm(v)
    lam_prev = 0.0
    for it in range(1, max_iter + 1):
        w = A @ v
        norm = np.linalg.norm(w)
        if norm == 0.0:
            return 0.0, v, it
        v = w / norm
        lam = float(v @ A @ v)
        if abs(lam - lam_prev) < tol * max(1.0, abs(lam)):
            return lam, v, it
        lam_prev = lam
    return lam_prev, v, max_iter
