"""Sampled curve in 2D: bridge between polar samples and the spectral view."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from mfc.core import MultiFocalCurve

if TYPE_CHECKING:
    from mfc.spectral import FourierSpectrum


@dataclass(frozen=True)
class Curve2D:
    curve: MultiFocalCurve
    origin: np.ndarray
    theta: np.ndarray
    r: np.ndarray

    def __post_init__(self) -> None:
        origin = np.asarray(self.origin, dtype=np.float64)
        theta = np.asarray(self.theta, dtype=np.float64)
        r = np.asarray(self.r, dtype=np.float64)
        if origin.shape != (2,):
            raise ValueError(f"origin must have shape (2,); got {origin.shape}")
        if theta.shape != r.shape or theta.ndim != 1:
            raise ValueError("theta and r must be 1D arrays of equal length")
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "theta", theta)
        object.__setattr__(self, "r", r)

    @cached_property
    def points(self) -> np.ndarray:
        return self.origin + self.r[:, np.newaxis] * np.stack(
            [np.cos(self.theta), np.sin(self.theta)], axis=-1
        )

    def to_fourier(self) -> "FourierSpectrum":
        from mfc.spectral import FourierSpectrum

        # Assumes uniform theta on [0, 2π); MultiFocalCurve.trace() guarantees this.
        coeffs = np.fft.fft(self.r)
        return FourierSpectrum(coeffs=coeffs, origin=self.origin)
