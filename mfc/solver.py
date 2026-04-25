"""Radial root-finding along rays from an interior origin (2D)."""

from __future__ import annotations

import numpy as np

from mfc.core import MultiFocalCurve


def solve_radius(
    curve: MultiFocalCurve,
    theta: np.ndarray,
    origin: np.ndarray | None = None,
    tol: float = 1e-12,
    max_iter: int = 60,
) -> np.ndarray:
    """Solve ``f(origin + r * (cos θ, sin θ)) = c`` for r along each ray.

    Returns an array of radii with the same shape as ``theta``. Convexity of
    ``f`` guarantees a unique positive root per ray when ``origin`` lies in
    the interior of the level set (true for the centroid whenever
    ``c >= c_min``).
    """
    if curve.M != 2:
        raise NotImplementedError("solve_radius is 2D-only in this version")

    theta = np.asarray(theta, dtype=np.float64)
    origin = curve.centroid if origin is None else np.asarray(origin, dtype=np.float64)

    # Unit ray directions, shape (K, 2).
    directions = np.stack([np.cos(theta), np.sin(theta)], axis=-1)

    def g(r: np.ndarray) -> np.ndarray:
        # points: (K, 2) = origin + r[:, None] * directions
        points = origin + r[..., np.newaxis] * directions
        return curve.implicit(points)

    lo = np.zeros_like(theta)
    hi = np.full_like(theta, float(curve.c))

    # Expand hi until g(hi) >= 0 everywhere. With origin=centroid this never
    # triggers (proof: sum_i ||P - F_i|| >= N * ||P - centroid|| = N*r, so
    # g(c) >= N*c - c >= 0 for N >= 1). Kept for robustness with custom origins.
    for _ in range(32):
        g_hi = g(hi)
        bad = g_hi < 0
        if not np.any(bad):
            break
        hi = np.where(bad, hi * 2.0, hi)
    else:
        raise RuntimeError("failed to bracket root; origin may lie outside the curve")

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        g_mid = g(mid)
        # Where g_mid < 0, root is above mid; else below.
        below = g_mid < 0.0
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
        if np.max(hi - lo) < tol:
            break

    return 0.5 * (lo + hi)
