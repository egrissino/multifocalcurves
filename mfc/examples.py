"""Canonical multi-focal curve configurations and a smoke-test entry point."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mfc.core import MultiFocalCurve


def unit_circle(c: float = 1.0) -> MultiFocalCurve:
    """N=1, F=(0,0). Level curve is the circle of radius c."""
    return MultiFocalCurve(foci=np.array([[0.0, 0.0]]), c=c)


def two_focus_ellipse(a: float = 1.5, focal_distance: float = 1.0) -> MultiFocalCurve:
    """Standard ellipse with semi-major axis ``a`` and foci at (±focal_distance, 0).

    Sum of distances to the foci on the ellipse equals 2a.
    """
    foci = np.array([[-focal_distance, 0.0], [focal_distance, 0.0]])
    return MultiFocalCurve(foci=foci, c=2.0 * a)


def regular_ngon_foci(n: int, radius: float = 1.0, c: float | None = None) -> MultiFocalCurve:
    """``n`` foci evenly spaced on a circle of given radius.

    ``c`` defaults to a value that gives a visibly non-degenerate curve
    (1.5 × c_min).
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    foci = radius * np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    return _from_foci(foci, c=c, fallback=radius)


def colinear_foci(
    n: int,
    spacing: float = 1.0,
    c: float | None = None,
) -> MultiFocalCurve:
    """``n`` foci evenly spaced along the x-axis, centered at the origin.

    Produces elongated convex shapes — minor axis stays close to the focal
    extent while the major axis stretches with ``c``.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    xs = spacing * (np.arange(n) - (n - 1) / 2.0)
    foci = np.stack([xs, np.zeros_like(xs)], axis=-1)
    return _from_foci(foci, c=c, fallback=spacing)


def rectangle_foci(
    width: float = 2.0,
    height: float = 1.0,
    c: float | None = None,
) -> MultiFocalCurve:
    """Four foci at the corners of a width × height rectangle, centered at origin.

    Yields a 2-fold-symmetric rounded-rectangle level curve.
    """
    w, h = width / 2.0, height / 2.0
    foci = np.array([[-w, -h], [w, -h], [w, h], [-w, h]])
    return _from_foci(foci, c=c, fallback=max(width, height))


def scalene_triangle_foci(c: float | None = None) -> MultiFocalCurve:
    """Three foci at the vertices of a scalene triangle (no rotational symmetry)."""
    foci = np.array([[-1.2, -0.6], [1.4, -0.4], [0.1, 1.3]])
    return _from_foci(foci, c=c, fallback=2.0)


def random_foci(
    n: int,
    seed: int = 0,
    scale: float = 1.0,
    c: float | None = None,
) -> MultiFocalCurve:
    """``n`` foci drawn from a 2D standard normal, scaled by ``scale``."""
    if n < 1:
        raise ValueError("n must be >= 1")
    rng = np.random.default_rng(seed)
    foci = scale * rng.standard_normal(size=(n, 2))
    return _from_foci(foci, c=c, fallback=scale)


def _from_foci(
    foci: np.ndarray,
    c: float | None,
    fallback: float,
    c_factor: float = 1.5,
) -> MultiFocalCurve:
    """Build a curve from foci, defaulting ``c`` to ``c_factor * c_min``.

    ``fallback`` is used when ``c_min == 0`` (e.g., a single focus at origin).
    """
    probe = MultiFocalCurve(foci=foci, c=1.0)
    if c is not None:
        c_value = c
    elif probe.c_min > 0.0:
        c_value = c_factor * probe.c_min
    else:
        c_value = fallback
    return MultiFocalCurve(foci=foci, c=c_value)


def _smoke_test(out_dir: Path) -> Path:
    import matplotlib.pyplot as plt

    from mfc.plotting import plot_curve_2d, plot_foci, plot_spectrum

    out_dir.mkdir(parents=True, exist_ok=True)
    curve = regular_ngon_foci(5, radius=1.0)
    traced = curve.trace(n_samples=1024)
    spectrum = traced.to_fourier()

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    plot_curve_2d(traced, ax=axes[0], color="black")
    plot_foci(curve, ax=axes[0])
    axes[0].set_title(f"5-focus regular configuration (c = {curve.c:.3f})")
    plot_spectrum(spectrum, ax=axes[1])
    axes[1].set_title(f"Fourier spectrum (order = {spectrum.symmetry_order()})")

    out = out_dir / "smoke.png"
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def main() -> None:
    from mfc.gallery import build_gallery

    root = Path(__file__).resolve().parent.parent / "out"
    print(f"wrote {_smoke_test(root)}")
    for p in build_gallery(root / "gallery"):
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
