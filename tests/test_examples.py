import numpy as np

from mfc.examples import regular_ngon_foci, two_focus_ellipse, unit_circle


def test_unit_circle_constructor():
    curve = unit_circle(c=2.5)
    assert curve.N == 1
    assert curve.M == 2
    assert curve.c == 2.5


def test_two_focus_ellipse_c_equals_2a():
    curve = two_focus_ellipse(a=2.0, focal_distance=1.0)
    assert curve.c == 4.0
    np.testing.assert_allclose(curve.foci, [[-1.0, 0.0], [1.0, 0.0]])


def test_regular_ngon_foci_on_circle():
    curve = regular_ngon_foci(6, radius=2.0)
    distances = np.linalg.norm(curve.foci, axis=1)
    np.testing.assert_allclose(distances, 2.0)
    # Centroid of a regular polygon is the origin.
    np.testing.assert_allclose(curve.centroid, [0.0, 0.0], atol=1e-12)
