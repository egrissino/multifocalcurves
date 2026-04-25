import numpy as np
import pytest
from scipy.optimize import brentq

from mfc.core import MultiFocalCurve
from mfc.solver import solve_radius


def test_circle_radius_constant():
    curve = MultiFocalCurve(foci=np.array([[0.0, 0.0]]), c=1.7)
    theta = np.linspace(0.0, 2 * np.pi, 64, endpoint=False)
    r = solve_radius(curve, theta)
    np.testing.assert_allclose(r, 1.7, atol=1e-12)


def test_ellipse_matches_polar_formula():
    # a = 1.5, foci at (±1, 0) → b = sqrt(a^2 - 1) = sqrt(1.25)
    a = 1.5
    foci = np.array([[-1.0, 0.0], [1.0, 0.0]])
    curve = MultiFocalCurve(foci=foci, c=2.0 * a)
    b = np.sqrt(a * a - 1.0)
    theta = np.linspace(0.0, 2 * np.pi, 256, endpoint=False)
    expected = a * b / np.sqrt(b * b * np.cos(theta) ** 2 + a * a * np.sin(theta) ** 2)
    r = solve_radius(curve, theta)
    np.testing.assert_allclose(r, expected, atol=1e-10)


def test_agrees_with_brentq():
    rng = np.random.default_rng(0)
    foci = rng.normal(size=(4, 2))
    curve = MultiFocalCurve(foci=foci, c=10.0)
    theta = rng.uniform(0, 2 * np.pi, size=20)
    origin = curve.centroid

    r_vec = solve_radius(curve, theta)

    def make_g(t):
        u = np.array([np.cos(t), np.sin(t)])
        return lambda r: curve.implicit(origin + r * u)

    r_brent = np.array([brentq(make_g(t), 0.0, 50.0, xtol=1e-14) for t in theta])
    np.testing.assert_allclose(r_vec, r_brent, atol=1e-10)


def test_off_centroid_origin():
    foci = np.array([[-1.0, 0.0], [1.0, 0.0]])
    curve = MultiFocalCurve(foci=foci, c=4.0)
    origin = np.array([0.2, -0.1])  # interior, not centroid
    theta = np.linspace(0.0, 2 * np.pi, 32, endpoint=False)
    r = solve_radius(curve, theta, origin=origin)

    # Implicit value at the recovered points must vanish.
    points = origin + r[:, None] * np.stack([np.cos(theta), np.sin(theta)], axis=-1)
    np.testing.assert_allclose(curve.implicit(points), 0.0, atol=1e-9)
