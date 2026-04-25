"""Multi-Focal Curve geometry and algorithms.

A multi-focal curve is the level set of f(P) = sum_i ||P - F_i|| at value c,
where {F_i} is a finite set of foci in R^M. f is convex, so every level set
is the boundary of a convex body and is star-shaped from any interior point.
This package solves and represents these curves via radial bisection from the
centroid followed by an FFT of r(theta).

See README.md for the math; see ``mfc.examples`` for runnable demos.
"""

from mfc.core import MultiFocalCurve
from mfc.solver import solve_radius
from mfc.trace import Curve2D
from mfc.spectral import FourierSpectrum
from mfc import gauge

__all__ = [
    "MultiFocalCurve",
    "solve_radius",
    "Curve2D",
    "FourierSpectrum",
    "gauge",
]
