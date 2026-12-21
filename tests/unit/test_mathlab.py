import numpy as np
import pytest

from neurograph.mathlab.linalg import covariance, pca, power_iteration
from neurograph.mathlab.optimize import (
    gradient_check,
    gradient_descent,
    newton,
    ridge_gradient,
    ridge_hessian,
    ridge_loss,
)


def test_covariance_matches_numpy():
    X = np.random.default_rng(0).standard_normal((200, 4))
    np.testing.assert_allclose(covariance(X), np.cov(X, rowvar=False), atol=1e-12)


def test_covariance_needs_two_rows():
    with pytest.raises(ValueError):
        covariance(np.ones((1, 3)))


def test_pca_matches_eigendecomposition_of_covariance():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((500, 3)) @ np.array([[3.0, 0, 0], [1, 1, 0], [0, 0.5, 0.2]])
    res = pca(X)
    evals = np.sort(np.linalg.eigvalsh(covariance(X)))[::-1]
    np.testing.assert_allclose(res.explained_variance_ratio, evals / evals.sum(), rtol=1e-10)
    assert np.isclose(res.explained_variance_ratio.sum(), 1.0)
    # components are orthonormal
    np.testing.assert_allclose(res.components @ res.components.T, np.eye(3), atol=1e-10)


def test_power_iteration_finds_dominant_eigenpair():
    A = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 0.5], [0.0, 0.5, 1.0]])
    lam, v, iters = power_iteration(A)
    evals, evecs = np.linalg.eigh(A)
    assert np.isclose(lam, evals[-1], rtol=1e-8)
    assert np.isclose(abs(v @ evecs[:, -1]), 1.0, atol=1e-6)
    assert iters < 1000


def test_power_iteration_rejects_bad_input():
    with pytest.raises(ValueError):
        power_iteration(np.array([[1.0, 2.0], [0.0, 1.0]]))  # not symmetric
    with pytest.raises(ValueError):
        power_iteration(np.ones((2, 3)))


def test_ridge_gradient_passes_numerical_check():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((80, 5))
    y = rng.standard_normal(80)
    f = lambda w: ridge_loss(w, X, y, 0.1)
    g = lambda w: ridge_gradient(w, X, y, 0.1)
    assert gradient_check(f, g, rng.standard_normal(5)) < 1e-6


def test_gradient_descent_converges_to_closed_form_ridge():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((300, 4))
    y = X @ np.array([1.0, -2.0, 0.5, 0.0]) + 0.1 * rng.standard_normal(300)
    alpha = 0.05
    w_closed = np.linalg.solve(X.T @ X / 300 + alpha * np.eye(4), X.T @ y / 300)
    w_gd, hist = gradient_descent(lambda w: ridge_gradient(w, X, y, alpha), np.zeros(4), lr=0.2, n_iter=5000)
    np.testing.assert_allclose(w_gd, w_closed, atol=1e-6)
    assert hist[-1] < hist[0]


def test_newton_solves_ridge_in_one_step():
    rng = np.random.default_rng(4)
    X = rng.standard_normal((120, 3))
    y = rng.standard_normal(120)
    alpha = 0.2
    w = newton(lambda w: ridge_gradient(w, X, y, alpha),
               lambda w: ridge_hessian(X, alpha), np.zeros(3), n_iter=3)
    w_closed = np.linalg.solve(X.T @ X / 120 + alpha * np.eye(3), X.T @ y / 120)
    np.testing.assert_allclose(w, w_closed, atol=1e-10)
