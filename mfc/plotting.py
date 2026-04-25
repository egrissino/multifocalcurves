"""Matplotlib helpers for visualizing curves, foci, and spectra."""

from __future__ import annotations

from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np

from mfc.core import MultiFocalCurve
from mfc.spectral import FourierSpectrum
from mfc.trace import Curve2D


def plot_curve_2d(curve: Curve2D, ax=None, **kwargs):
    if ax is None:
        _, ax = plt.subplots()
    pts = np.vstack([curve.points, curve.points[:1]])  # close the loop
    ax.plot(pts[:, 0], pts[:, 1], **kwargs)
    ax.set_aspect("equal")
    return ax


def plot_family_2d(curves: Iterable[Curve2D], ax=None, **kwargs):
    if ax is None:
        _, ax = plt.subplots()
    for c in curves:
        plot_curve_2d(c, ax=ax, **kwargs)
    return ax


def plot_foci(curve: MultiFocalCurve, ax=None, **kwargs):
    if ax is None:
        _, ax = plt.subplots()
    style = {"marker": "x", "color": "red", "linestyle": "none"}
    style.update(kwargs)
    ax.plot(curve.foci[:, 0], curve.foci[:, 1], **style)
    ax.set_aspect("equal")
    return ax


def plot_spectrum(spectrum: FourierSpectrum, ax=None, **kwargs):
    """Plot ``|ĉ_k|`` versus ``k`` on log-log axes (DC term is omitted).

    Log-log makes two patterns visible at once: the polynomial decay rate of
    the smooth tail (slope on log-log) and the symmetry of the active modes
    (peaks lie at multiples of the symmetry order).
    """
    if ax is None:
        _, ax = plt.subplots()
    half = spectrum.K // 2 + 1
    mags = np.abs(spectrum.coeffs[:half])
    k = np.arange(1, half)
    style = {"basefmt": " ", "markerfmt": "o", "linefmt": "C0-"}
    style.update(kwargs)
    markerline, stemlines, _ = ax.stem(k, mags[1:], **style)
    markerline.set_markersize(3)
    stemlines.set_linewidth(0.6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("frequency index k  (log)")
    ax.set_ylabel("|ĉ_k|  (log)")
    return ax
