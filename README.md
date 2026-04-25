# Multi-Focal Curves

Geometry and algorithms for the generalization of conic sections to arbitrary
foci counts and ambient dimensions.

---

## Background

A *multi-focal curve* is the level set of a sum-of-distances functional. Given
`N` foci `{F_i}` in `R^M` and a constant `c`:

```
C(F, c) = { P ∈ R^M  :  Σ_i ||P − F_i|| = c }
```

By varying `c` over `[c_min, ∞)` the family of level sets sweeps out a
foliation of `R^M`. The whole structure generalizes circles, ellipses, and
spheres in a unified way — and once `N ≥ 3` opens up convex shapes that
classical conic sections can't reach.

---

## Theory

### Definition

Indexing foci by `i = 1..N` and ambient coordinates by `j = 1..M`:

```
f(P)  =  Σ_i sqrt( Σ_j (P_j − F_ij)^2 )      (the level functional)
C_c   =  { P : f(P) = c }                    (the level curve at constant c)
```

The minimum of `f` is attained at the centroid `P_c = mean(F)`:

```
c_min  =  f(P_c)  =  Σ_i ||P_c − F_i||
```

For `c < c_min` the level set is empty; for `c = c_min` it is the single
point `P_c`; for `c > c_min` it is the boundary of a convex body.

### Canonical examples

| `M` | `N` | foci          | `c`   | level curve            |
|-----|-----|---------------|-------|------------------------|
| 2   | 1   | `(0, 0)`      | `R`   | circle, radius `R`     |
| 3   | 1   | `(0, 0, 0)`   | `R`   | sphere, radius `R`     |
| 2   | 2   | `(±d, 0)`     | `2a`  | ellipse, semi-major `a`, foci at `±d` |

### Convexity (the load-bearing fact)

`f` is a sum of convex functions (each `||P − F_i||` is convex in `P`), hence
convex. Therefore every sublevel set `{P : f(P) ≤ c}` is a convex body, and
every level curve is the boundary of a convex body. Two consequences:

1. **Star-shapedness**. A convex body is star-shaped from every interior
   point. In particular, every ray from `P_c` (or any interior point) hits
   the level curve in **exactly one** point.
2. **No spurious branches**. There's no need to track multi-valued solutions
   along a ray, no missed components, no marching-cube-style ambiguity.

### Polar parameterization (the solver)

Convexity makes a one-dimensional root-find tractable. Along the ray
`P(r) = P_c + r·û`, the function

```
g(r)  =  Σ_i ||P_c + r·û − F_i||  −  c
```

is convex in `r`, with `g(0) = c_min − c < 0` (assuming `c > c_min`) and
`g(r) → ∞`. So there is a unique positive root, found by bisection on
`[0, c]`. Vectorizing across an array of `θ` values (in 2D) or
`(θ, φ)` pairs (in 3D) makes the whole curve a single batched root-find.

Implementation: `mfc.solver.solve_radius` (vectorized bisection,
`~60` iterations for full float64 precision).

### Spectral representation

Once `r(θ)` is sampled at `K` uniform points on `[0, 2π)`, an FFT gives
its expansion in the Laplacian eigenbasis on the circle:

```
r(θ)  =  Σ_k  ĉ_k  e^{ikθ}
```

(For 3D the analogous basis is spherical harmonics; not yet implemented.)
This basis is useful because:

- **Symmetries are sparse**. A configuration with `j`-fold rotational
  symmetry has `ĉ_k = 0` unless `j | k`. So `gcd` of the indices of
  active modes recovers the symmetry order.
- **Rotations are diagonal**. Rotating the curve by angle `α` multiplies
  `ĉ_k` by `e^{−ikα}`.
- **Smooth shapes are compressible**. High-frequency modes decay quickly;
  truncation gives controlled approximations.
- **Operations are linearizable**. Group-theoretic and gauge operations
  often become linear in the spectral basis even when they're nasty in
  Cartesian coordinates — a likely path toward research goals 3 & 4.

Implementation: `mfc.spectral.FourierSpectrum`.

### Gauge symmetries

Any element of the 2D similarity group `Sim(2)` (translation, rotation,
reflection, uniform scaling) acts on the configuration data `(F, c)` and
produces a level curve that is the same rigid transformation of the original
level curve. Concretely, if `T` acts on `R^M` by `P → A·P + t` (with
`A ∈ O(M)`) and on the scale by `c → λ·c`, then

```
T · C(F, c)  =  C(A·F + t, λ·c)
```

`f` itself is *equivariant* under this action — the level curves transform
along with the data. This gives a clean factorization of the parameter
space:

- **Equivariant operations** (`mfc.gauge.translate`, `rotate`, `scale`,
  `reflect`) move curves around without changing their shape.
- **Invariants** (`mfc.gauge.gauge_invariants`) are descriptors that don't
  change under the group action: focus count `N`, dimension `M`, and the
  ratio `c / c_min` are the simplest. Spectral magnitudes
  `|ĉ_k| / |ĉ_0|` and the symmetry order are also invariant.
- **Canonical form** (`mfc.gauge.canonicalize`) picks a unique
  representative from each orbit by fixing the gauge: subtract the
  centroid, rotate so the outermost focus lies on the positive x-axis,
  scale so `c_min = 1`. Two curves are gauge-equivalent iff they
  canonicalize to the same form (up to a residual reflection ambiguity
  for chiral configurations).

The orbit/canonical form picture is the natural setting for the larger
research questions: which group operations on configurations preserve
which geometric properties, and which orbits have cryptographic structure.
`mfc/gauge.py` is the entry point — currently small, deliberately so.

---

## Package layout

```
mfc/
├── core.py        MultiFocalCurve — frozen dataclass, foci + c, sum_dist, implicit
├── solver.py      solve_radius — vectorized bisection on rays from the centroid
├── trace.py       Curve2D — sampled (θ, r) along with cached cartesian points
├── spectral.py    FourierSpectrum — FFT view, rotate / truncate / symmetry_order
├── gauge.py       Sim(2) action + canonicalize + gauge_invariants
├── plotting.py    matplotlib helpers (pure functions, no state)
├── examples.py    canonical configurations, smoke-test entry point
└── gallery.py     reviewable PNG renderer (build_gallery)

tests/
├── test_core.py       MultiFocalCurve mechanics + validation
├── test_solver.py     solver vs analytic forms + scipy.brentq cross-check
├── test_geometry.py   23 cases: Circle, Ellipse, Sphere implicit-equation match
├── test_spectral.py   FFT round-trip, symmetry detection, rotation/truncation
├── test_gauge.py      Sim(2) equivariance, invariants, canonical form, group axioms
├── test_examples.py   example constructors place foci correctly
└── test_gallery.py    end-to-end gallery render produces valid PNGs
```

68 tests, all passing.

---

## API at a glance

```python
from mfc import MultiFocalCurve, gauge
from mfc.examples import regular_ngon_foci, scalene_triangle_foci

curve = regular_ngon_foci(5, radius=1.0)        # MultiFocalCurve
traced = curve.trace(n_samples=512)              # Curve2D (uniform-θ samples)
spectrum = traced.to_fourier()                   # FourierSpectrum

spectrum.symmetry_order()                        # → 5
spectrum.rotate(np.pi / 7).to_curve(curve)       # rotation as phase shift

# Gauge actions and gauge fixing
moved = gauge.translate(curve, [3.0, 1.0])
big   = gauge.scale(moved, 2.5)
canon, params = gauge.canonicalize(big)          # canonical form + the gauge applied
gauge.gauge_invariants(curve)                    # {'N': 5, 'M': 2, 'c_over_c_min': ...}
```

---

## Examples

All in `mfc/examples.py`.

| Constructor                                   | Configuration                                    |
|-----------------------------------------------|--------------------------------------------------|
| `unit_circle(c=1.0)`                          | N=1, F=(0,0). The trivial baseline.              |
| `two_focus_ellipse(a, focal_distance)`        | Standard ellipse, `c = 2a`.                      |
| `regular_ngon_foci(n, radius, c=None)`        | `n` foci on a circle of given radius.            |
| `colinear_foci(n, spacing, c=None)`           | `n` evenly-spaced foci along the x-axis.         |
| `rectangle_foci(width, height, c=None)`       | 4 foci at the corners of a rectangle.            |
| `scalene_triangle_foci(c=None)`               | 3 asymmetric foci; no rotational symmetry.       |
| `random_foci(n, seed, scale, c=None)`         | `n` standard-normal foci, reproducible by seed.  |

When `c` is omitted, all constructors default to `1.5 × c_min` (a balanced
default that gives a visibly non-degenerate, mildly lobed curve).

---

## Gallery

Run `python -m mfc.gallery` (or `python -m mfc.examples` for the gallery
plus a smoke-test image). Output goes to `out/gallery/`.

| File | Content |
|------|---------|
| `01_basic.png`     | Unit circle, translated circle, two-focus ellipse — analytic baselines. |
| `02_polygons.png`  | Regular `N`-gon foci for `N = 3..8`, `c` chosen just past the outermost focus so the lobed structure is visible. |
| `03_complex.png`   | Colinear N=3 (lens), colinear N=5, 2×1 rectangle, scalene triangle. |
| `04_levels.png`    | 10 nested level curves per configuration (square / pentagon / random-7), showing how shapes round out toward circles as `c` grows. |
| `05_spectra.png`   | Six configurations paired with their Fourier spectra — visual confirmation of the symmetry-order detector. |
| `06_gauge.png`     | A Sim(2) orbit (base + 6 random transformations) and its collapse to a single curve under `canonicalize`. |

---

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[test]"
```

## Run

```bash
.venv/bin/pytest                  # 68 tests
.venv/bin/python -m mfc.examples  # smoke + gallery → out/
```

---

## Status and roadmap

**Done (v0).**
- Polar-bisection solver with convexity-guaranteed uniqueness.
- Fourier spectral representation, symmetry detection, rotation and
  truncation in coefficient space.
- Sim(2) gauge action with canonical form.
- 2D-only; analytic verification against Circle, Ellipse, and (via the
  implicit equation) Sphere.
- Reviewable gallery covering basic shapes, polygon families, complex /
  asymmetric configurations, level-set families, spectra, and a gauge
  orbit.

**Next.**
- 3D extension: `Curve3D` parameterized by `(θ, φ)`, spherical-harmonic
  spectral basis. The implicit equation already works in 3D; only the
  solver and trace need lifting.
- Beyond Sim(2): identify which group operations on `(F, c)` preserve
  the curve (gauge proper) versus those that move within the moduli
  space. Likely candidates worth probing: focus permutations,
  shifts of duplicated foci, and continuous deformations along
  invariant submanifolds.
- Cryptographic structure: explore whether spectral coefficients of
  high-`N` curves give a useful one-way map, or whether the moduli
  space has any group structure that can be exploited.
