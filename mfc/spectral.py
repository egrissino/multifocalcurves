"""Fourier spectrum of r(θ): the Laplacian eigenbasis on the circle."""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from mfc.core import MultiFocalCurve
    from mfc.trace import Curve2D


@dataclass(frozen=True)
class FourierSpectrum:
    coeffs: np.ndarray
    origin: np.ndarray

    def __post_init__(self) -> None:
        coeffs = np.asarray(self.coeffs, dtype=np.complex128)
        origin = np.asarray(self.origin, dtype=np.float64)
        if coeffs.ndim != 1:
            raise ValueError("coeffs must be 1D")
        if origin.shape != (2,):
            raise ValueError(f"origin must have shape (2,); got {origin.shape}")
        object.__setattr__(self, "coeffs", coeffs)
        object.__setattr__(self, "origin", origin)

    @property
    def K(self) -> int:
        return self.coeffs.shape[0]

    def to_curve(
        self,
        curve: "MultiFocalCurve",
        n_samples: int | None = None,
    ) -> "Curve2D":
        """Inverse FFT back to a sampled Curve2D.

        ``n_samples`` defaults to the spectrum length. Other values are not
        supported in this version.
        """
        from mfc.trace import Curve2D

        if n_samples is not None and n_samples != self.K:
            raise NotImplementedError("resampling via spectrum not yet supported")

        r = np.fft.ifft(self.coeffs).real
        theta = np.linspace(0.0, 2.0 * np.pi, self.K, endpoint=False)
        return Curve2D(curve=curve, origin=self.origin, theta=theta, r=r)

    def rotate(self, angle: float) -> "FourierSpectrum":
        """Rotate the curve by ``angle`` radians (phase shift in spectrum)."""
        k = np.fft.fftfreq(self.K, d=1.0 / self.K)  # 0, 1, ..., K/2-1, -K/2, ..., -1
        phase = np.exp(-1j * k * angle)
        return FourierSpectrum(coeffs=self.coeffs * phase, origin=self.origin)

    def truncate(self, k_max: int) -> "FourierSpectrum":
        """Zero coefficients with frequency index above ``k_max``."""
        if k_max < 0:
            raise ValueError("k_max must be non-negative")
        new = np.zeros_like(self.coeffs)
        new[: k_max + 1] = self.coeffs[: k_max + 1]
        if k_max >= 1:
            new[-k_max:] = self.coeffs[-k_max:]
        return FourierSpectrum(coeffs=new, origin=self.origin)

    def symmetry_order(self, atol: float = 1e-8) -> int | None:
        """Detect rotational symmetry order from coefficient sparsity.

        Returns the largest j such that all nonzero modes have index a
        multiple of j, with magnitudes compared relative to the largest
        nonzero mode. Returns ``None`` if r(θ) is effectively constant
        (a circle — symmetric under every rotation).
        """
        half = self.K // 2 + 1
        mags = np.abs(self.coeffs[1:half])
        if mags.size == 0:
            return None
        peak = mags.max()
        if peak < atol:
            return None
        threshold = atol * peak
        active = np.where(mags > threshold)[0] + 1  # back to 1-based k indices
        if active.size == 0:
            return None
        order = active[0]
        for k in active[1:]:
            order = gcd(int(order), int(k))
            if order == 1:
                return 1
        return int(order)
