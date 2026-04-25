"""Domain object: a multi-focal curve defined by foci and a level constant."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from mfc.trace import Curve2D


@dataclass(frozen=True)
class MultiFocalCurve:
    foci: np.ndarray
    c: float

    def __post_init__(self) -> None:
        foci = np.asarray(self.foci, dtype=np.float64)
        if foci.ndim != 2:
            raise ValueError(f"foci must be 2D (N, M); got shape {foci.shape}")
        object.__setattr__(self, "foci", foci)
        object.__setattr__(self, "c", float(self.c))

    @property
    def N(self) -> int:
        return self.foci.shape[0]

    @property
    def M(self) -> int:
        return self.foci.shape[1]

    @cached_property
    def centroid(self) -> np.ndarray:
        return self.foci.mean(axis=0)

    @cached_property
    def c_min(self) -> float:
        return float(np.linalg.norm(self.foci - self.centroid, axis=1).sum())

    def sum_dist(self, points: np.ndarray) -> np.ndarray:
        """Sum of distances from each point to every focus.

        ``points`` may have any leading shape ``(..., M)``. Returns the sum
        with the trailing dimension contracted out, shape ``(...)``.
        """
        p = np.asarray(points, dtype=np.float64)
        if p.shape[-1] != self.M:
            raise ValueError(
                f"points trailing dim {p.shape[-1]} != ambient dim {self.M}"
            )
        # broadcast: (..., 1, M) - (N, M) -> (..., N, M)
        diff = p[..., np.newaxis, :] - self.foci
        return np.linalg.norm(diff, axis=-1).sum(axis=-1)

    def implicit(self, points: np.ndarray) -> np.ndarray:
        """f(P) - c. Zero on the curve, negative inside, positive outside."""
        return self.sum_dist(points) - self.c

    def is_valid(self) -> bool:
        return self.c >= self.c_min

    def trace(self, n_samples: int = 512) -> "Curve2D":
        """Sample the curve at uniform angles around the centroid (2D only)."""
        if self.M != 2:
            raise NotImplementedError("trace() is 2D-only in this version")
        from mfc.solver import solve_radius
        from mfc.trace import Curve2D

        theta = np.linspace(0.0, 2.0 * np.pi, n_samples, endpoint=False)
        r = solve_radius(self, theta)
        return Curve2D(curve=self, origin=self.centroid, theta=theta, r=r)
