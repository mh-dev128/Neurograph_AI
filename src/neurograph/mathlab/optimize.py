"""Optimisation: gradient descent, Newton's method and numerical gradient checking."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def numerical_gradient(f: Callable[[np.ndarray], float], x: np.ndarray, h: float = 1e-6) -> np.ndarray:
    """Central-difference approximation of the gradient of a scalar function."""
    x = np.asarray(x, dtype=float)
    g = np.zeros_like(x)
    for i in range(x.size):
        e = np.zeros_like(x)
        e.flat[i] = h
        g.flat[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g


def gradient_check(
    f: Callable[[np.ndarray], float], grad: Callable[[np.ndarray], np.ndarray], x: np.ndarray
) -> float:
    """Relative error between analytic and numerical gradients (small means correct)."""
    g = np.asarray(grad(x), dtype=float)
    gn = numerical_gradient(f, x)
    denom = max(np.linalg.norm(g) + np.linalg.norm(gn), 1e-12)
    return float(np.linalg.norm(g - gn) / denom)


def gradient_descent(
    grad: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    lr: float,
    n_iter: int = 1000,
    tol: float = 1e-10,
) -> tuple[np.ndarray, list[float]]:
    """Fixed-step gradient descent. Returns the final point and the gradient-norm history."""
    x = np.asarray(x0, dtype=float).copy()
    history: list[float] = []
    for _ in range(n_iter):
        g = grad(x)
        gn = float(np.linalg.norm(g))
        history.append(gn)
        if gn < tol:
            break
        x = x - lr * g
    return x, history


def newton(
    grad: Callable[[np.ndarray], np.ndarray],
    hess: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    n_iter: int = 50,
    tol: float = 1e-12,
) -> np.ndarray:
    """Newton's method for smooth convex problems. Solves H step = g each iteration."""
    x = np.asarray(x0, dtype=float).copy()
    for _ in range(n_iter):
        g = grad(x)
        if np.linalg.norm(g) < tol:
            break
        x = x - np.linalg.solve(hess(x), g)
    return x


def ridge_loss(w: np.ndarray, X: np.ndarray, y: np.ndarray, alpha: float) -> float:
    n = X.shape[0]
    r = X @ w - y
    return float(r @ r / n + alpha * w @ w)


def ridge_gradient(w: np.ndarray, X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Exact gradient of ridge_loss: d/dw [ ||Xw-y||^2 / n + alpha ||w||^2 ]."""
    n = X.shape[0]
    return 2 * X.T @ (X @ w - y) / n + 2 * alpha * w


def ridge_hessian(X: np.ndarray, alpha: float) -> np.ndarray:
    n = X.shape[0]
    return 2 * X.T @ X / n + 2 * alpha * np.eye(X.shape[1])
