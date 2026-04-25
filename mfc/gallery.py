"""Render reviewable PNG galleries of multi-focal curve configurations.

Run ``python -m mfc.gallery`` to write images to ``out/gallery/``.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mfc import gauge
from mfc.core import MultiFocalCurve
from mfc.examples import (
    colinear_foci,
    random_foci,
    rectangle_foci,
    regular_ngon_foci,
    scalene_triangle_foci,
    two_focus_ellipse,
    unit_circle,
)
from mfc.plotting import plot_curve_2d, plot_foci, plot_spectrum


def _draw(ax, curve: MultiFocalCurve, c_values=None, title: str | None = None,
          n_samples: int = 512) -> None:
    """Draw one or more level curves of ``curve`` together with its foci."""
    values = [curve.c] if c_values is None else list(c_values)
    cmap = plt.get_cmap("viridis")
    for i, cv in enumerate(values):
        traced = replace(curve, c=cv).trace(n_samples=n_samples)
        color = "black" if len(values) == 1 else cmap(i / max(len(values) - 1, 1))
        plot_curve_2d(traced, ax=ax, color=color, linewidth=1.2)
    plot_foci(curve, ax=ax)
    ax.grid(True, alpha=0.25)
    ax.set_aspect("equal")
    if title:
        ax.set_title(title, fontsize=10)


def _c_just_outside_foci(foci: np.ndarray, alpha: float = 0.05) -> float:
    """Pick c just above max_i f(F_i): produces a tightly-lobed level curve.

    At this level, the curve has just emerged past the outermost focus, so
    its shape is dominated by the focal configuration rather than rounding
    out toward a circle.
    """
    probe = MultiFocalCurve(foci=foci, c=1.0)
    f_at_foci = probe.sum_dist(foci)
    return float(np.max(f_at_foci) * (1.0 + alpha))


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _basic_shapes(out: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    _draw(axes[0], unit_circle(c=1.0), title="Unit circle  (N=1, c=1)")

    translated = MultiFocalCurve(foci=np.array([[2.0, 1.0]]), c=1.5)
    _draw(axes[1], translated, title="Translated circle  (F=(2,1), c=1.5)")

    _draw(
        axes[2],
        two_focus_ellipse(a=1.5, focal_distance=1.0),
        title="Ellipse  (a=1.5, c_focus=1.0, c=2a=3)",
    )
    return _save(fig, out / "01_basic.png")


def _polygon_family(out: Path) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for ax, n in zip(axes.flat, range(3, 9)):
        base = regular_ngon_foci(n, radius=1.0)
        # Pick c just past the outermost focus so the lobed shape is visible.
        curve = replace(base, c=_c_just_outside_foci(base.foci))
        order = curve.trace(n_samples=512).to_fourier().symmetry_order()
        _draw(ax, curve, title=f"Regular {n}-gon foci  (c={curve.c:.3f}, symmetry order = {order})")
    return _save(fig, out / "02_polygons.png")


def _complex_shapes(out: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(11, 11))
    _draw(axes[0, 0], colinear_foci(3, spacing=1.0),
          title="Colinear foci  (N=3 on x-axis)")
    _draw(axes[0, 1], colinear_foci(5, spacing=0.6),
          title="Colinear foci  (N=5 on x-axis)")
    _draw(axes[1, 0], rectangle_foci(width=2.0, height=1.0),
          title="Rectangle foci  (2×1)")
    _draw(axes[1, 1], scalene_triangle_foci(),
          title="Scalene triangle foci  (no rotational symmetry)")
    return _save(fig, out / "03_complex.png")


def _level_families(out: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))

    cases = [
        ("Square foci  (1.4×1.4)", rectangle_foci(width=1.4, height=1.4)),
        ("Pentagon foci  (radius=1)", regular_ngon_foci(5, radius=1.0)),
        ("Random 7 foci, seed=3", random_foci(7, seed=3, scale=1.0)),
    ]
    for ax, (title, curve) in zip(axes, cases):
        c_low = _c_just_outside_foci(curve.foci, alpha=0.02)
        c_high = curve.c_min * 3.0
        levels = np.linspace(c_low, c_high, 10)
        _draw(ax, curve, c_values=levels,
              title=f"{title}\n{len(levels)} level curves, c ∈ [{c_low:.2f}, {c_high:.2f}]")

    return _save(fig, out / "04_levels.png")


def _spectra(out: Path) -> Path:
    """Pair each shape's curve with its Fourier spectrum side-by-side."""
    raw_cases = [
        ("Pentagon (regular 5-gon)", regular_ngon_foci(5, radius=1.0)),
        ("Hexagon (regular 6-gon)", regular_ngon_foci(6, radius=1.0)),
        ("Rectangle 2×1", rectangle_foci(width=2.0, height=1.0)),
        ("Scalene triangle", scalene_triangle_foci()),
        ("Random 4 foci, seed=1", random_foci(4, seed=1)),
        ("Colinear N=4", colinear_foci(4, spacing=0.7)),
    ]
    # Tighten c so the lobed structure shows up in both the curve and spectrum.
    cases = [
        (title, replace(c, c=_c_just_outside_foci(c.foci))) for title, c in raw_cases
    ]
    fig, axes = plt.subplots(len(cases), 2, figsize=(12, 3.2 * len(cases)))
    for (title, curve), (ax_curve, ax_spec) in zip(cases, axes):
        traced = curve.trace(n_samples=512)
        spectrum = traced.to_fourier()
        _draw(ax_curve, curve, title=f"{title}  (c = {curve.c:.3f})")
        plot_spectrum(spectrum, ax=ax_spec)
        order = spectrum.symmetry_order()
        ax_spec.set_title(f"Fourier spectrum  (symmetry order = {order})", fontsize=10)
    return _save(fig, out / "05_spectra.png")


def _gauge_orbit(out: Path) -> Path:
    """Visualize a Sim(2) orbit and its collapse under ``canonicalize``."""
    base = replace(scalene_triangle_foci(), c=_c_just_outside_foci(scalene_triangle_foci().foci))
    rng = np.random.default_rng(42)

    transforms = []
    for _ in range(6):
        offset = rng.uniform(-3.0, 3.0, size=2)
        angle = rng.uniform(0.0, 2.0 * np.pi)
        factor = rng.uniform(0.5, 2.0)
        cur = gauge.translate(base, offset)
        cur = gauge.rotate(cur, angle)
        cur = gauge.scale(cur, factor)
        transforms.append(cur)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    cmap = plt.get_cmap("tab10")

    # Panel 1: the base curve
    _draw(axes[0], base, title=f"Base curve (scalene triangle, c={base.c:.3f})")

    # Panel 2: the orbit — base plus 6 random Sim(2) transformations
    for i, cur in enumerate(transforms):
        plot_curve_2d(cur.trace(), ax=axes[1], color=cmap(i), linewidth=1.2, alpha=0.85)
    plot_curve_2d(base.trace(), ax=axes[1], color="black", linewidth=2.2)
    plot_foci(base, ax=axes[1])
    axes[1].set_title("Sim(2) orbit: base + 6 random translate∘rotate∘scale")
    axes[1].grid(True, alpha=0.25)
    axes[1].set_aspect("equal")

    # Panel 3: every member of the orbit canonicalized — should overlap exactly
    for i, cur in enumerate(transforms):
        canon, _ = gauge.canonicalize(cur)
        plot_curve_2d(canon.trace(), ax=axes[2], color=cmap(i), linewidth=1.2, alpha=0.85)
    canon_base, _ = gauge.canonicalize(base)
    plot_curve_2d(canon_base.trace(), ax=axes[2], color="black",
                  linewidth=2.0, linestyle="--")
    plot_foci(canon_base, ax=axes[2])
    axes[2].set_title("After canonicalize(): orbit collapses to one curve")
    axes[2].grid(True, alpha=0.25)
    axes[2].set_aspect("equal")

    return _save(fig, out / "06_gauge.png")


def build_gallery(out_dir: Path) -> list[Path]:
    """Render the full gallery to ``out_dir``. Returns paths of written PNGs."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        _basic_shapes(out_dir),
        _polygon_family(out_dir),
        _complex_shapes(out_dir),
        _level_families(out_dir),
        _spectra(out_dir),
        _gauge_orbit(out_dir),
    ]


def main() -> None:
    out = Path(__file__).resolve().parent.parent / "out" / "gallery"
    paths = build_gallery(out)
    for p in paths:
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
