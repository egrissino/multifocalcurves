"""Cross-check the implicit equation against analytic Circle, Ellipse, and Sphere forms.

These tests don't exercise the polar solver — they validate that
``MultiFocalCurve.sum_dist`` / ``implicit`` reproduce the textbook geometric
defining equations on and off the surface, in both 2D and 3D.
"""

import numpy as np
import pytest

from mfc.core import MultiFocalCurve


# ---------------------------------------------------------------------------
# Circle: M=2, N=1, F=(0,0), c=R  →  x² + y² = R²
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("R", [0.5, 1.0, 2.7, 100.0])
def test_circle_implicit_zero_on_curve(R):
    curve = MultiFocalCurve(foci=np.array([[0.0, 0.0]]), c=R)
    theta = np.linspace(0.0, 2.0 * np.pi, 512, endpoint=False)
    points = R * np.stack([np.cos(theta), np.sin(theta)], axis=-1)
    np.testing.assert_allclose(curve.implicit(points), 0.0, atol=1e-12)


def test_circle_implicit_off_curve_matches_analytic():
    R = 1.0
    curve = MultiFocalCurve(foci=np.array([[0.0, 0.0]]), c=R)
    rng = np.random.default_rng(0)
    points = rng.normal(size=(200, 2))
    expected = np.linalg.norm(points, axis=-1) - R  # |P| - R
    np.testing.assert_allclose(curve.implicit(points), expected, atol=1e-12)


def test_circle_centroid_and_c_min():
    curve = MultiFocalCurve(foci=np.array([[0.0, 0.0]]), c=1.0)
    np.testing.assert_allclose(curve.centroid, [0.0, 0.0])
    assert curve.c_min == 0.0


# ---------------------------------------------------------------------------
# Ellipse: M=2, N=2, F=(±c_focus,0), c=2a  →  x²/a² + y²/b² = 1, b² = a² − c_focus²
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "a,c_focus",
    [(1.5, 1.0), (2.0, 1.5), (5.0, 3.0), (10.0, 0.1)],
)
def test_ellipse_implicit_zero_on_parametric_curve(a, c_focus):
    b = np.sqrt(a * a - c_focus * c_focus)
    foci = np.array([[-c_focus, 0.0], [c_focus, 0.0]])
    curve = MultiFocalCurve(foci=foci, c=2.0 * a)
    t = np.linspace(0.0, 2.0 * np.pi, 512, endpoint=False)
    points = np.stack([a * np.cos(t), b * np.sin(t)], axis=-1)
    np.testing.assert_allclose(curve.implicit(points), 0.0, atol=1e-12)


def test_ellipse_vertices_satisfy_2a():
    a, c_focus = 2.0, 1.5
    b = np.sqrt(a * a - c_focus * c_focus)
    foci = np.array([[-c_focus, 0.0], [c_focus, 0.0]])
    curve = MultiFocalCurve(foci=foci, c=2.0 * a)
    vertices = np.array(
        [[a, 0.0], [-a, 0.0], [0.0, b], [0.0, -b]]
    )
    np.testing.assert_allclose(curve.sum_dist(vertices), 2.0 * a, atol=1e-12)


def test_ellipse_focus_distance_at_minor_vertex_equals_a():
    """At (0, ±b) each focus is exactly distance a away."""
    a, c_focus = 3.0, 2.0
    b = np.sqrt(a * a - c_focus * c_focus)
    foci = np.array([[-c_focus, 0.0], [c_focus, 0.0]])
    minor_vertex = np.array([[0.0, b]])
    diff = minor_vertex[..., np.newaxis, :] - foci
    distances = np.linalg.norm(diff, axis=-1)
    np.testing.assert_allclose(distances, a, atol=1e-12)


def test_ellipse_centroid_is_center():
    a, c_focus = 2.5, 1.0
    foci = np.array([[-c_focus, 0.0], [c_focus, 0.0]])
    curve = MultiFocalCurve(foci=foci, c=2.0 * a)
    np.testing.assert_allclose(curve.centroid, [0.0, 0.0])
    assert curve.c_min == pytest.approx(2.0 * c_focus)


# ---------------------------------------------------------------------------
# Sphere: M=3, N=1, F=(0,0,0), c=R  →  x² + y² + z² = R²
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("R", [0.5, 1.0, 4.2, 50.0])
def test_sphere_implicit_zero_on_random_surface_points(R):
    """Sample 500 uniformly-distributed points on the sphere of radius R."""
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(500, 3))
    points = R * raw / np.linalg.norm(raw, axis=-1, keepdims=True)

    curve = MultiFocalCurve(foci=np.array([[0.0, 0.0, 0.0]]), c=R)
    np.testing.assert_allclose(curve.implicit(points), 0.0, atol=1e-12)


def test_sphere_implicit_zero_on_spherical_grid():
    """θ ∈ [0, 2π), φ ∈ [0, π] grid — the standard spherical parameterization."""
    R = 2.0
    theta = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    phi = np.linspace(0.0, np.pi, 16)
    th, ph = np.meshgrid(theta, phi, indexing="ij")
    points = R * np.stack(
        [np.sin(ph) * np.cos(th), np.sin(ph) * np.sin(th), np.cos(ph)],
        axis=-1,
    )
    curve = MultiFocalCurve(foci=np.array([[0.0, 0.0, 0.0]]), c=R)
    np.testing.assert_allclose(curve.implicit(points), 0.0, atol=1e-12)


def test_sphere_implicit_off_curve_matches_analytic():
    R = 2.0
    curve = MultiFocalCurve(foci=np.array([[0.0, 0.0, 0.0]]), c=R)
    points = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 5.0], [3.0, 4.0, 0.0]])
    expected = np.linalg.norm(points, axis=-1) - R  # 1-2, 5-2, 5-2 = -1, 3, 3
    np.testing.assert_allclose(curve.implicit(points), expected, atol=1e-12)


def test_sphere_centroid_and_c_min():
    curve = MultiFocalCurve(foci=np.array([[0.0, 0.0, 0.0]]), c=4.0)
    np.testing.assert_allclose(curve.centroid, [0.0, 0.0, 0.0])
    assert curve.c_min == 0.0


def test_sphere_2d_solver_rejects_3d():
    """Sanity: the 2D solver / trace must refuse 3D curves cleanly."""
    curve = MultiFocalCurve(foci=np.array([[0.0, 0.0, 0.0]]), c=1.0)
    with pytest.raises(NotImplementedError):
        curve.trace()


# ---------------------------------------------------------------------------
# Translated configurations — confirms dimension-agnostic correctness when
# the centroid is not the origin.
# ---------------------------------------------------------------------------

def test_translated_circle():
    center = np.array([3.0, -2.0])
    R = 1.5
    curve = MultiFocalCurve(foci=center[np.newaxis, :], c=R)
    theta = np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)
    points = center + R * np.stack([np.cos(theta), np.sin(theta)], axis=-1)
    np.testing.assert_allclose(curve.implicit(points), 0.0, atol=1e-12)
    np.testing.assert_allclose(curve.centroid, center)


def test_translated_sphere():
    center = np.array([1.0, 2.0, -3.0])
    R = 2.0
    curve = MultiFocalCurve(foci=center[np.newaxis, :], c=R)
    rng = np.random.default_rng(11)
    raw = rng.normal(size=(200, 3))
    points = center + R * raw / np.linalg.norm(raw, axis=-1, keepdims=True)
    np.testing.assert_allclose(curve.implicit(points), 0.0, atol=1e-12)
    np.testing.assert_allclose(curve.centroid, center)
