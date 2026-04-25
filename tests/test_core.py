import numpy as np
import pytest

from mfc.core import MultiFocalCurve


def test_dimensions_inferred():
    curve = MultiFocalCurve(foci=np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]]), c=5.0)
    assert curve.N == 3
    assert curve.M == 2


def test_centroid_and_c_min():
    foci = np.array([[-1.0, 0.0], [1.0, 0.0]])
    curve = MultiFocalCurve(foci=foci, c=3.0)
    np.testing.assert_allclose(curve.centroid, [0.0, 0.0])
    # Centroid at origin, distance 1 to each focus, sum = 2.
    assert curve.c_min == pytest.approx(2.0)


def test_sum_dist_broadcast():
    curve = MultiFocalCurve(foci=np.array([[0.0, 0.0]]), c=1.0)
    points = np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 4.0]])
    np.testing.assert_allclose(curve.sum_dist(points), [1.0, 2.0, 5.0])


def test_implicit_zero_on_circle():
    curve = MultiFocalCurve(foci=np.array([[0.0, 0.0]]), c=2.0)
    points = 2.0 * np.stack(
        [np.cos(np.linspace(0, 2 * np.pi, 16, endpoint=False)),
         np.sin(np.linspace(0, 2 * np.pi, 16, endpoint=False))],
        axis=-1,
    )
    np.testing.assert_allclose(curve.implicit(points), 0.0, atol=1e-12)


def test_is_valid():
    foci = np.array([[-1.0, 0.0], [1.0, 0.0]])
    assert MultiFocalCurve(foci=foci, c=3.0).is_valid()
    assert not MultiFocalCurve(foci=foci, c=1.0).is_valid()


def test_foci_validation():
    with pytest.raises(ValueError):
        MultiFocalCurve(foci=np.array([0.0, 0.0]), c=1.0)
