import numpy as np

from mfc.examples import regular_ngon_foci, two_focus_ellipse, unit_circle


def test_round_trip_ellipse():
    curve = two_focus_ellipse(a=1.5, focal_distance=1.0)
    traced = curve.trace(n_samples=512)
    spectrum = traced.to_fourier()
    recovered = spectrum.to_curve(curve)
    np.testing.assert_allclose(recovered.r, traced.r, atol=1e-10)


def test_round_trip_pentagon():
    curve = regular_ngon_foci(5, radius=1.0)
    traced = curve.trace(n_samples=512)
    spectrum = traced.to_fourier()
    recovered = spectrum.to_curve(curve)
    np.testing.assert_allclose(recovered.r, traced.r, atol=1e-10)


def test_circle_has_no_higher_modes():
    curve = unit_circle(c=2.0)
    traced = curve.trace(n_samples=256)
    spectrum = traced.to_fourier()
    # All non-DC modes should be ~0.
    assert np.max(np.abs(spectrum.coeffs[1:])) < 1e-9


def test_pentagon_has_5_fold_symmetry():
    curve = regular_ngon_foci(5, radius=1.0)
    spectrum = curve.trace(n_samples=512).to_fourier()
    assert spectrum.symmetry_order() == 5


def test_ellipse_has_2_fold_symmetry():
    curve = two_focus_ellipse(a=1.5, focal_distance=1.0)
    spectrum = curve.trace(n_samples=512).to_fourier()
    assert spectrum.symmetry_order() == 2


def test_rotate_phase_shift_matches_real_rotation():
    # Rotating the spectrum and inverting should give the same r values
    # as solving on the curve at shifted angles.
    curve = regular_ngon_foci(3, radius=1.0)
    traced = curve.trace(n_samples=256)
    spectrum = traced.to_fourier()
    angle = 0.4
    rotated = spectrum.rotate(angle).to_curve(curve)
    # r(θ) of rotated curve == r(θ - angle) of original
    from mfc.solver import solve_radius

    expected = solve_radius(curve, traced.theta - angle)
    np.testing.assert_allclose(rotated.r, expected, atol=1e-10)


def test_truncate_keeps_low_modes():
    curve = regular_ngon_foci(7, radius=1.0)
    spectrum = curve.trace(n_samples=512).to_fourier()
    truncated = spectrum.truncate(k_max=3)
    # All modes above k=3 should be zero.
    assert np.all(truncated.coeffs[4 : 512 - 3] == 0.0)
    # DC mode is preserved.
    assert truncated.coeffs[0] == spectrum.coeffs[0]
