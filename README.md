<div align="center">

# MathBridge AI

**An AI-powered symbolic mathematics solver & step-by-step tutor — built brain-first for an iPad & Apple Notes workflow.**

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![SymPy](https://img.shields.io/badge/Engine-SymPy-3B5526)
![Tests](https://img.shields.io/badge/Tests-2%2C812%20passing-brightgreen)
![Milestone](https://img.shields.io/badge/Status-Milestone%201%20Complete%20(v0.1)-brightgreen)

</div>

---

## Overview

**MathBridge AI** helps students solve mathematical problems—from algebra to multivariable calculus—with **clear step-by-step explanations** and **independent answer verification**, instead of just outputting a final number.

**Development philosophy:** *"Build the mathematical brain first. Then build the eyes."*
**Milestone 1 (`Mathematics Solver v0.1`)** is now complete as a modular, tested terminal platform before moving to Milestone 2 (handwriting recognition) and Apple Shortcuts integration.

---

## Supported Features (Milestone 1)

| Category | Example Inputs | Capabilities |
| :--- | :--- | :--- |
| **Expressions & Powers** | `3^2 + 4^2`, `(x + 2)^2` | Square/power detection, expansion & simplification |
| **Equations** | `2x + 4 = 10`, `x^2 + 5x + 6 = 0`, `x^3 + 3x^2 + 5x = 86` | Degree-aware labels (Linear, Quadratic, Cubic), factoring & quadratic formula steps |
| **Systems of Equations** | `xy = 6, x + y = 6`, `2x + y = 10, x - y = 2` | Automatic `xy` → `x·y` splitting, linear & nonlinear systems |
| **Equality Checks** | `3^2 + 4^2 = 5^2` | Verifies symbolic or numeric identities (`True` / `False`) |
| **Differentiation** | `diff x^3 * sin(x)`, `d/dx e^(2x)`, `diff (x^2 + 1)^4` | Power, Product, Quotient, Chain, Trig, Inverse Trig, Exp/Log & Log-Diff rules + finite-difference verification |
| **Partial Differentiation** | `partial x^2*y + y^3`, `partial x^3*y^2 wrt x, y` | Single-variable, full gradient (`∂f/∂x, ∂f/∂y`), and mixed higher-order partials |
| **Integration** | `integrate x*cos(x)`, `integrate 2x*cos(x^2)`, `integrate sin(x) from 0 to pi` | Indefinite & definite, u-substitution, IBP (LIATE), textbook $e^{kx}(k\,f + f')$ cancellation, auto curve/area PNG plot & FTC verification |
| **Double Integration** | `double integrate x*y`, `double integrate x*y from x = 0 to y, y = 0 to 1` | Indefinite & definite iterated integrals, rectangular & variable-bound regions, auto 2D region + 3D surface PNG plot & quadrature verification |
| **Triple & Multiple Integration** | `triple integrate x*y*z`, `quadruple integrate x*y*z*w`, `integrate ... dx dy dz` | 3D, 4D & $N$-fold iterated integrals, auto 3D volume/field PNG plot & $O(N)$ / 3D quadrature verification |
| **Limits & Taylor Series** | `limit sin(x)/x as x -> 0`, `limit 1/x as x -> 0+`, `taylor cos(x) degree 4` | Two-sided, one-sided, infinity & DNE detection; Taylor/Maclaurin series + derivative verification |
| **Differential Equations (ODEs)** | `y' + 2y = 0`, `y'' + y = 0, y(0) = 1, y'(0) = 0`, `dy/dx = 3*x^2` | 1st/2nd/higher-order ODEs & Initial Value Problems via `dsolve` + `checkodesol` verification |
| **Matrices & Linear Algebra** | `det [[1, 2], [3, 4]]`, `inv [4, 7; 2, 6]`, `eigenvalues [[2, 1], [1, 2]]`, `solve [[2, 1], [1, 3]] * x = [[5], [5]]` | Determinant, inverse, transpose, RREF, rank, trace, eigenvalues/vectors, arithmetic & `Ax = b` systems |
| **2D & 3D Function Graphing** | `plot sin(x)`, `plot sin(x), cos(x) from -pi to pi`, `plot3d sin(x)*cos(y) from -pi to pi` | 2D single/multi-curve plots, 3D surface mesh & contour plots, asymptote/domain-gap handling & PNG export |
| **Clean Formatting** | `√`, `∛`, `²`, `³`, `≈` | Readable Unicode math output + decimal approximations for radical/complex roots |

---

## Example Terminal Sessions

```text
MathBridge > integrate x*cos(x)
Detected : Indefinite Integration
Method   : Integration by Parts
Steps    :
  1. Set up indefinite integral: ∫ (x · cos(x)) dx
  2. Apply Integration by Parts (LIATE): let u = x, dv = cos(x) dx
  3. Compute du = (1) dx and v = sin(x)
  4. Use ∫ u dv = u·v - ∫ v du
  5. Result: x · sin(x) + cos(x) + C
Answer   : ∫ (x · cos(x)) dx = x · sin(x) + cos(x) + C
Verified : True
```

```text
MathBridge > integrate e^x * (tan(x) + sec(x)^2)
Detected : Indefinite Integration
Method   : Exponential Cancellation Rule
Steps    :
  1. Set up indefinite integral: ∫ ((tan(x) + sec(x)²)·exp(x)) dx
  2. Recognize textbook pattern ∫ e^(kx)·(k·f(x) + f'(x)) dx = e^(kx)·f(x) + C
  3. Here e^(kx) = exp(x) and f(x) = tan(x)
  4. Result: exp(x)·tan(x) + C
Answer   : ∫ ((tan(x) + sec(x)²)·exp(x)) dx = exp(x)·tan(x) + C
Verified : True
```

```text
MathBridge > diff x^3 * sin(x)
Detected : Differentiation
Method   : Product Rule
Steps    :
  1. Differentiate x³ · sin(x) with respect to x: d/dx[x³ · sin(x)]
  2. Identify Product Rule: u = x³, v = sin(x)
  3. Compute derivatives: u' = 3x², v' = cos(x)
  4. Apply u'·v + u·v' = (3x²)·(sin(x)) + (x³)·(cos(x))
  5. Simplify: x² · (x · cos(x) + 3sin(x))
Answer   : d/dx[x³ · sin(x)] = x² · (x · cos(x) + 3sin(x))
Verified : True
```

```text
MathBridge > xy = 6 , x + y = 6
Detected : Nonlinear System of Equations
Method   : Simultaneous Nonlinear System (Substitution)
Steps    :
  1. Equation 1: x · y = 6
  2. Equation 2: x + y = 6
  3. Identify variables to solve for: x, y
  4. Use substitution between equations to reduce to a single-variable equation, then solve.
  5. Solution 1: x = 3 - √3, y = √3 + 3
  6. Solution 2: x = √3 + 3, y = 3 - √3
Answer 1 : x = 3 - √3 (≈ 1.2680),  y = √3 + 3 (≈ 4.7320)
Answer 2 : x = √3 + 3 (≈ 4.7320),  y = 3 - √3 (≈ 1.2680)
Verified : True
```

---

## Sample Plotted Graphs (`docs/graphs/`)

| Function | Rendered PNG |
| :--- | :--- |
| `plot x^6 - 5x^4 + 4x^2` | ![Steep Polynomial](docs/graphs/01_steep_polynomial.png) |
| `plot sin(x), cos(x) from -2*pi to 2*pi` | ![Trig Multi-Curve](docs/graphs/02_trig_multi_curve.png) |
| `plot sin(x), x - x^3/6 from -3 to 3` | ![Taylor Approximation](docs/graphs/03_taylor_approximation.png) |
| `plot exp(-0.2*x)*cos(4*x) from 0 to 10` | ![Damped Oscillation](docs/graphs/04_damped_oscillation.png) |
| `plot 1/(x^2 - 1) from -4 to 4` | ![Rational Asymptotes](docs/graphs/05_rational_asymptotes.png) |
| `plot sin((x - 2)^(-1))` | ![Rapid Singularity](docs/graphs/06_rapid_singularity.png) |
| `plot sqrt(25 - x^2), -sqrt(25 - x^2) from -5 to 5` | ![Circle Radicals](docs/graphs/07_circle_radicals.png) |
| `plot e^x, ln(x) from 0.1 to 4` | ![Exponential and Log](docs/graphs/08_exp_and_ln.png) |
| `integrate sin(x) from 0 to pi` (auto-plot) | ![Definite Integral Area](docs/graphs/09_definite_integral_area.png) |
| `double integrate x*y from x = 0 to sqrt(1 - y^2), y = 0 to 1` (auto-plot) | ![Double Integral Region & Surface](docs/graphs/10_double_integral_region_3d.png) |
| `triple integrate x*y*z from x = 0 to 1, y = 0 to 1 - x, z = 0 to 1 - x - y` (auto-plot) | ![Triple Integral 3D Volume](docs/graphs/11_triple_integral_volume.png) |
| `plot3d sin(x)*cos(y) from -pi to pi` | ![3D Surface Mesh](docs/graphs/12_surface_3d_sin_cos.png) |

---

## Command Cheatsheet

- **Equations:** `2x + 4 = 10` · `x^2 + 5x + 6 = 0` · `x^3 + 3x^2 + 5x = 86`
- **Systems:** `xy = 6, x + y = 6` · `2x + y = 10, x - y = 2`
- **Differentiation:** `diff x^3 * sin(x)` · `d/dx (x^2 + 1)^4` · `diff t^2 wrt t`
- **Partial Differentiation:** `partial x^2*y + y^3` · `del/del x sin(xy)` · `partial x^3*y^2 wrt x, y`
- **Integration:** `integrate x*cos(x)` · `integrate 2x * cos(x^2) dx` · `integrate sin(x) from 0 to pi`
- **Double Integration:** `double integrate x*y` · `integrate x*sin(y) dx dy` · `double integrate 1 from x = 0 to 1, y = 0 to sqrt(1 - x^2)`
- **Triple & Multiple Integration:** `triple integrate x*y*z` · `triple integrate x*y*z from x = 0 to 1, y = 0 to 1 - x, z = 0 to 1 - x - y` · `quadruple integrate x*y*z*w`
- **Limits & Taylor Series:** `limit sin(x)/x as x -> 0` · `limit 1/x as x -> 0+` · `taylor sin(x) order 6` · `taylor ln(x) around x = 1 order 4`
- **ODEs:** `y' + 2y = 0, y(0) = 3` · `y'' + y = 0, y(0) = 1, y'(0) = 0` · `dy/dx = 3*x^2`
- **Matrices:** `det [[1, 2], [3, 4]]` · `inv [4, 7; 2, 6]` · `rref [[1, 2, 3], [2, 4, 6]]` · `eigenvalues [[2, 1], [1, 2]]` · `solve [[2, 1], [1, 3]] * x = [[5], [5]]`
- **2D & 3D Graphing:** `plot sin(x)` · `plot sin(x), cos(x) from -pi to pi` · `plot3d sin(x)*cos(y) from -pi to pi` · `plot z = x^2 - y^2 from x = -3 to 3, y = -3 to 3`

---

## Project Architecture

```text
MathBridge/
├── docs/
│   ├── HANDOFF.md               # Partner handoff & macOS M1 interface guide
│   └── graphs/                  # Sample exported 2D, 3D & integral PNG renders
├── mathbridge/
│   ├── main.py                  # Interactive terminal CLI entry point (with auto-plot)
│   ├── parser/                  # Expression & command parsing (SymPy transformations)
│   ├── classifier/              # Problem type & polynomial degree detection
│   ├── solver/                  # Symbolic solving engine (SymPy, ODEs, limits, series)
│   ├── graphing/                # 2D curves, 3D surfaces & 1D/2D/3D integral Matplotlib plotters
│   ├── preprocessing/           # OpenCV handwritten math image cleaning (Dark Mode, crop, pad)
│   ├── recognition/             # OCR LaTeX-to-MathBridge command translator
│   ├── steps/                   # Step-by-step tutor + Unicode math formatter
│   └── verification/            # Independent substitution, quadrature, ODE & limit checks
├── tests/                       # 2,812 automated pytest cases
└── requirements.txt             # Python dependencies (sympy, pytest, matplotlib, opencv-python, pillow)
```

### Automated Test Suite (`2,812 passing`)

| Test File | Scope | Cases |
| :--- | :--- | :--- |
| `tests/test_200_equations.py` | Linear, quadratic, systems, squares & equality checks | 201 |
| `tests/test_500_differentiation.py` | 10 progressive difficulty levels (constants to nested chains) | 501 |
| `tests/test_200_partial_differentiation.py` | Single partials, 2D/3D gradients, trig/exp/log & mixed partials | 201 |
| `tests/test_600_integration.py` | 12 textbook calculus families (indefinite & definite) | 601 |
| `tests/test_integration.py` | Core, special-function, definite & 100 user benchmark integration cases | 114 |
| `tests/test_500_double_integration.py` | 10 tiers of indefinite, rectangular & variable-bound 2D double integrals | 501 |
| `tests/test_double_integration.py` | Core indefinite, rectangular, circular & float-quadrature double integral tests | 11 |
| `tests/test_multi_integration.py` | 200+ triple, quadruple, 5-fold, tetrahedral & spherical octant volume tests | 211 |
| `tests/test_matrix.py` | 200+ random float & symbolic matrix tests (`det`, `inv`, `rref`, `eigen`, `Ax = b`) | 213 |
| `tests/test_graphing.py` | 2D single/multi-curve plots, domain gaps, asymptotes, validation & PNG verification | 112 |
| `tests/test_3d_graphing.py` | 3D surface mesh & contour plots (`plot3d`, `graph3d`, `plot z = ...`) & validation | 16 |
| `tests/test_integral_plotting.py` | Auto-generated shaded-area, 2D region/3D surface & 3D volume plots on solve | 9 |
| `tests/test_limits_and_series.py` | Two-sided, one-sided, infinity & DNE limits + Taylor/Maclaurin expansions | 25 |
| `tests/test_ode.py` | 1st/2nd/higher-order ODEs, IVPs & `checkodesol` verification | 16 |
| `tests/test_preprocessing.py` | OpenCV image cleanup (Dark Mode auto-invert, RGBA white-bg, dust trim & pad) | 5 |
| `tests/test_latex_translator.py` | End-to-end LaTeX-to-MathBridge translation & solve verification | 33 |
| `tests/test_basic_platform.py`, `test_steps.py`, `test_system_equations.py`, `test_formatting_and_cubic.py`, `test_differentiation.py`, `test_partial_differentiation.py`, `test_setup.py` | Core unit, formatting, validation & edge-case tests | 42 |

---

## Quickstart (Windows & macOS)

### 1. Clone the repository
```bash
git clone https://github.com/jaivardhansingh0502/MathBridge.git
cd MathBridge
```

### 2. Create & activate a virtual environment
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Run MathBridge & Tests
```bash
python -m mathbridge.main
python -m pytest
```

---

## Roadmap

- [x] **Milestone 1 Complete (`v0.1` Mathematical Brain):**
  - Modular architecture (`parser → classifier → solver → steps → verification`)
  - Algebra, systems of equations, degree-aware polynomials & Unicode formatting
  - Differentiation, partial differentiation, indefinite & definite integration
  - **2,812 passing automated tests** (see [docs/HANDOFF.md](docs/HANDOFF.md) for Mac partner setup & integration interfaces)
- [ ] **Milestone 2 (In Progress):** Handwriting Recognition (OpenCV preprocessing + LaTeX translator complete; OCR model integration next)
- [ ] **Milestone 3:** End-to-End Pipeline (Image → Recognition → Solver → Verification)
- [ ] **Milestone 4:** FastAPI Backend & Structured JSON API
- [ ] **Milestone 5–6:** iPad & Apple Notes Shortcut Integration (MathBridge AI v1.0)
