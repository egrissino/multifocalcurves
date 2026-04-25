"""Smoke-test the gallery renderer end-to-end.

These tests don't validate the visual content — they confirm that every
gallery entry can be built and produces a non-trivial PNG. The shape
math is covered by ``test_geometry.py``; this only guards against
regressions in the rendering pipeline.
"""

import matplotlib

matplotlib.use("Agg")  # headless backend for CI

from mfc.gallery import build_gallery
from mfc.examples import (
    colinear_foci,
    random_foci,
    rectangle_foci,
    scalene_triangle_foci,
)


def test_build_gallery_writes_all_panels(tmp_path):
    paths = build_gallery(tmp_path)
    assert len(paths) == 6
    for p in paths:
        assert p.exists(), f"missing gallery panel: {p}"
        assert p.stat().st_size > 5_000, f"suspiciously small PNG: {p} ({p.stat().st_size} B)"


def test_colinear_foci_layout():
    curve = colinear_foci(5, spacing=0.5)
    assert curve.N == 5
    assert curve.M == 2
    # All foci on x-axis, centered at origin.
    assert all(curve.foci[:, 1] == 0.0)
    assert curve.centroid[0] == 0.0


def test_rectangle_foci_geometry():
    curve = rectangle_foci(width=4.0, height=2.0)
    assert curve.N == 4
    assert curve.M == 2
    expected = {(-2.0, -1.0), (2.0, -1.0), (2.0, 1.0), (-2.0, 1.0)}
    got = {tuple(row) for row in curve.foci.tolist()}
    assert got == expected


def test_scalene_triangle_has_no_rotational_symmetry():
    curve = scalene_triangle_foci()
    spectrum = curve.trace(n_samples=512).to_fourier()
    # No nontrivial j>1 should divide all active mode indices.
    assert spectrum.symmetry_order() == 1


def test_random_foci_reproducible():
    a = random_foci(6, seed=42)
    b = random_foci(6, seed=42)
    c = random_foci(6, seed=43)
    assert (a.foci == b.foci).all()
    assert not (a.foci == c.foci).all()
