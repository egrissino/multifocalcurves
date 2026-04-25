"""Verify the Sim(2) action on multi-focal curves is correctly equivariant
on the level curve and identifies the right invariants."""

import numpy as np
import pytest

from mfc import gauge
from mfc.core import MultiFocalCurve
from mfc.examples import (
    rectangle_foci,
    regular_ngon_foci,
    scalene_triangle_foci,
    two_focus_ellipse,
    unit_circle,
)


# ---------------------------------------------------------------------------
# Equivariance: gauge action on (foci, c) reproduces the spatial transform of
# the level curve, point-for-point.
# ---------------------------------------------------------------------------

def test_translate_shifts_curve_pointwise():
    base = two_focus_ellipse(a=2.0, focal_distance=1.0)
    offset = np.array([3.0, -1.5])
    moved = gauge.translate(base, offset)
    np.testing.assert_allclose(
        moved.trace().points, base.trace().points + offset, atol=1e-10
    )


def test_rotate_equivariance():
    """Points on the rotated curve, un-rotated, lie on the base curve.

    This is parameterization-free: ``trace`` samples uniform angles from each
    curve's own centroid, so rotation does not preserve the sample-to-sample
    correspondence. Equivariance is the correct claim about the level set.
    """
    base = scalene_triangle_foci()
    angle = 0.7
    rotated = gauge.rotate(base, angle)
    cos, sin = np.cos(-angle), np.sin(-angle)
    R_inv = np.array([[cos, -sin], [sin, cos]])
    points_back = rotated.trace().points @ R_inv.T
    np.testing.assert_allclose(base.implicit(points_back), 0.0, atol=1e-10)


def test_scale_dilates_curve_pointwise():
    base = scalene_triangle_foci()
    factor = 2.5
    scaled = gauge.scale(base, factor)
    # Trace samples from centroid; centroid scales by factor about origin.
    np.testing.assert_allclose(
        scaled.trace().points, factor * base.trace().points, atol=1e-9
    )


def test_reflect_equivariance():
    base = scalene_triangle_foci()
    flipped = gauge.reflect(base, normal=[0.0, 1.0])  # reflect across x-axis
    flip_y = np.array([[1.0, 0.0], [0.0, -1.0]])
    points_back = flipped.trace().points @ flip_y.T  # involution: same matrix
    np.testing.assert_allclose(base.implicit(points_back), 0.0, atol=1e-10)


def test_compose_translate_rotate_scale_equivariance():
    """Compose t∘R∘s, then verify the inverse maps points back onto the base curve."""
    base = rectangle_foci(width=2.0, height=1.0)
    offset = np.array([1.0, 0.5])
    angle = 0.4
    factor = 2.0
    transformed = gauge.scale(gauge.rotate(gauge.translate(base, offset), angle), factor)

    # Inverse: scale by 1/factor, rotate by -angle, translate by -offset.
    cos, sin = np.cos(-angle), np.sin(-angle)
    R_inv = np.array([[cos, -sin], [sin, cos]])
    points_back = (transformed.trace().points / factor) @ R_inv.T - offset
    np.testing.assert_allclose(base.implicit(points_back), 0.0, atol=1e-9)


# ---------------------------------------------------------------------------
# Invariants: c/c_min, N, M, symmetry_order are preserved under Sim(2).
# ---------------------------------------------------------------------------

def test_c_over_c_min_invariant_under_translate():
    base = scalene_triangle_foci()
    moved = gauge.translate(base, [10.0, -7.0])
    inv_b = gauge.gauge_invariants(base)
    inv_m = gauge.gauge_invariants(moved)
    assert inv_m["c_over_c_min"] == pytest.approx(inv_b["c_over_c_min"])


def test_c_over_c_min_invariant_under_rotate_and_scale():
    base = rectangle_foci(width=3.0, height=1.0)
    transformed = gauge.scale(gauge.rotate(base, 1.2), 4.0)
    assert (
        gauge.gauge_invariants(transformed)["c_over_c_min"]
        == pytest.approx(gauge.gauge_invariants(base)["c_over_c_min"])
    )


def test_symmetry_order_invariant_under_rotation():
    base = regular_ngon_foci(5, radius=1.0)
    rotated = gauge.rotate(base, 0.31415)
    assert (
        rotated.trace(n_samples=512).to_fourier().symmetry_order()
        == base.trace(n_samples=512).to_fourier().symmetry_order()
    )


def test_relative_spectrum_invariant_under_scale():
    base = scalene_triangle_foci()
    scaled = gauge.scale(base, 7.3)
    s_b = base.trace(n_samples=512).to_fourier().coeffs
    s_s = scaled.trace(n_samples=512).to_fourier().coeffs
    rel_b = np.abs(s_b[1:50]) / np.abs(s_b[0])
    rel_s = np.abs(s_s[1:50]) / np.abs(s_s[0])
    np.testing.assert_allclose(rel_s, rel_b, atol=1e-9)


# ---------------------------------------------------------------------------
# Canonical form
# ---------------------------------------------------------------------------

def test_canonicalize_centers_centroid():
    base = scalene_triangle_foci()
    moved = gauge.translate(base, [5.0, 5.0])
    canon, params = gauge.canonicalize(moved)
    np.testing.assert_allclose(canon.centroid, [0.0, 0.0], atol=1e-10)
    np.testing.assert_allclose(params["translation"], -moved.centroid)


def test_canonicalize_normalizes_c_min():
    base = scalene_triangle_foci()
    canon, _ = gauge.canonicalize(gauge.scale(base, 4.7))
    assert canon.c_min == pytest.approx(1.0)


def test_canonicalize_aligns_outer_focus_to_positive_x_axis():
    base = scalene_triangle_foci()
    canon, _ = gauge.canonicalize(gauge.rotate(base, 1.3))
    distances = np.linalg.norm(canon.foci, axis=1)
    outer = canon.foci[np.argmax(distances)]
    assert outer[0] > 0.0
    assert abs(outer[1]) < 1e-10


def test_canonicalize_idempotent():
    base = scalene_triangle_foci()
    once, _ = gauge.canonicalize(base)
    twice, _ = gauge.canonicalize(once)
    np.testing.assert_allclose(twice.foci, once.foci, atol=1e-10)
    assert twice.c == pytest.approx(once.c)


def test_translate_then_rotate_then_scale_canonicalize_to_same_form():
    base = scalene_triangle_foci()
    a = gauge.canonicalize(base)[0]
    transformed = gauge.scale(gauge.rotate(gauge.translate(base, [3.0, 4.0]), 0.7), 2.0)
    b = gauge.canonicalize(transformed)[0]
    np.testing.assert_allclose(b.foci, a.foci, atol=1e-9)
    assert b.c == pytest.approx(a.c, abs=1e-9)


# ---------------------------------------------------------------------------
# Group structure: closed under composition; identity exists; inverses exist.
# ---------------------------------------------------------------------------

def test_translate_inverse():
    base = unit_circle(c=1.0)
    offset = np.array([2.0, -3.0])
    out = gauge.translate(gauge.translate(base, offset), -offset)
    np.testing.assert_allclose(out.foci, base.foci, atol=1e-12)


def test_rotate_inverse():
    base = scalene_triangle_foci()
    angle = 0.8
    out = gauge.rotate(gauge.rotate(base, angle), -angle)
    np.testing.assert_allclose(out.foci, base.foci, atol=1e-10)


def test_scale_inverse():
    base = rectangle_foci()
    factor = 3.0
    out = gauge.scale(gauge.scale(base, factor), 1.0 / factor)
    np.testing.assert_allclose(out.foci, base.foci, atol=1e-12)
    assert out.c == pytest.approx(base.c)


def test_reflect_is_involution():
    base = scalene_triangle_foci()
    out = gauge.reflect(gauge.reflect(base, normal=[1.0, 1.0]), normal=[1.0, 1.0])
    np.testing.assert_allclose(out.foci, base.foci, atol=1e-12)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def test_scale_rejects_nonpositive():
    with pytest.raises(ValueError):
        gauge.scale(unit_circle(), 0.0)
    with pytest.raises(ValueError):
        gauge.scale(unit_circle(), -1.0)


def test_translate_rejects_wrong_dimension():
    with pytest.raises(ValueError):
        gauge.translate(unit_circle(), [1.0, 2.0, 3.0])
