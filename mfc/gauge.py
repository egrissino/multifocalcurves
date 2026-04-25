"""Gauge symmetries: the action of the similarity group Sim(2) on multi-focal curves.

The level-set functional ``f(P) = sum_i ||P - F_i||`` is preserved (up to
relabeling) under translations, rotations, reflections, and uniform scaling.
This module exposes those operations as functions on ``MultiFocalCurve`` and
identifies a handful of quantities that are gauge invariant — the natural
shape descriptors that don't depend on placement, orientation, or size.

Conventions:

* Rotations and reflections act about the origin, not the centroid. Compose
  with ``translate`` to act about another point.
* Scaling is uniform (a single positive factor); ``c`` and ``foci`` scale
  together so the curve dilates rigidly.
* All operations are 2D in this version.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from mfc.core import MultiFocalCurve

__all__ = [
    "translate",
    "rotate",
    "scale",
    "reflect",
    "canonicalize",
    "gauge_invariants",
]


# ---------------------------------------------------------------------------
# Forward action of the similarity group
# ---------------------------------------------------------------------------

def translate(curve: MultiFocalCurve, offset) -> MultiFocalCurve:
    """``F_i → F_i + offset``. The level curve translates rigidly by ``offset``."""
    offset = np.asarray(offset, dtype=np.float64)
    if offset.shape != (curve.M,):
        raise ValueError(f"offset must have shape ({curve.M},); got {offset.shape}")
    return replace(curve, foci=curve.foci + offset)


def rotate(curve: MultiFocalCurve, angle: float) -> MultiFocalCurve:
    """Rotate every focus about the origin by ``angle`` radians (2D only)."""
    if curve.M != 2:
        raise NotImplementedError("rotate is 2D-only in this version")
    cos, sin = np.cos(angle), np.sin(angle)
    R = np.array([[cos, -sin], [sin, cos]])
    return replace(curve, foci=curve.foci @ R.T)


def scale(curve: MultiFocalCurve, factor: float) -> MultiFocalCurve:
    """Uniform scaling about the origin by ``factor`` (must be positive).

    Both foci and ``c`` scale together so the level curve dilates rigidly.
    """
    if factor <= 0.0:
        raise ValueError("scale factor must be strictly positive")
    return replace(curve, foci=curve.foci * factor, c=curve.c * factor)


def reflect(curve: MultiFocalCurve, normal) -> MultiFocalCurve:
    """Reflect through the line (2D) with given ``normal`` vector through the origin."""
    if curve.M != 2:
        raise NotImplementedError("reflect is 2D-only in this version")
    n = np.asarray(normal, dtype=np.float64)
    norm = np.linalg.norm(n)
    if norm == 0.0:
        raise ValueError("normal must be nonzero")
    n = n / norm
    R = np.eye(2) - 2.0 * np.outer(n, n)
    return replace(curve, foci=curve.foci @ R.T)


# ---------------------------------------------------------------------------
# Canonical form (gauge fixing)
# ---------------------------------------------------------------------------

def canonicalize(curve: MultiFocalCurve) -> tuple[MultiFocalCurve, dict]:
    """Return a similarity-equivalent curve in canonical position.

    Three gauge conditions are imposed in order:

    1. **Translation**: subtract the centroid so the centroid is at the origin.
    2. **Rotation**: rotate so the focus farthest from the origin lies on the
       positive x-axis. (Ties: argmax picks the lexicographically first focus.)
    3. **Scaling**: rescale so ``c_min == 1``; ``c`` becomes ``c / c_min``.

    Returns ``(canonical_curve, params)`` where ``params`` records the
    translation, rotation angle, and scale factor that were applied — enough
    to invert the action.

    Limitation: a residual reflection ambiguity remains for chiral
    configurations. Two curves that are mirror images of each other will both
    canonicalize to themselves; equivalence-up-to-reflection requires an
    additional check.
    """
    if curve.M != 2:
        raise NotImplementedError("canonicalize is 2D-only in this version")

    t = -curve.centroid
    cur = translate(curve, t)

    distances = np.linalg.norm(cur.foci, axis=1)
    if np.max(distances) > 1e-12:
        idx = int(np.argmax(distances))
        ref = cur.foci[idx]
        angle = -float(np.arctan2(ref[1], ref[0]))
        cur = rotate(cur, angle)
    else:
        angle = 0.0

    if cur.c_min > 0.0:
        s = 1.0 / cur.c_min
        cur = scale(cur, s)
    else:
        s = 1.0

    return cur, {"translation": t, "rotation": angle, "scale": s}


# ---------------------------------------------------------------------------
# Gauge invariants
# ---------------------------------------------------------------------------

def gauge_invariants(curve: MultiFocalCurve) -> dict:
    """Quantities preserved under every element of Sim(2) ⋉ permutations.

    These are the natural shape descriptors — anything that should "be the
    same" between two gauge-equivalent curves. The set is deliberately small
    and stable; spectral invariants (relative |ĉ_k|, symmetry order) require
    tracing and live on ``FourierSpectrum``.
    """
    c_min = curve.c_min
    return {
        "N": curve.N,
        "M": curve.M,
        "c_over_c_min": curve.c / c_min if c_min > 0.0 else float("inf"),
    }
