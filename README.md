<div align="center">

# MathBridge AI

**An AI-powered symbolic mathematics solver & step-by-step tutor — built brain-first for an iPad & Apple Notes workflow.**

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![SymPy](https://img.shields.io/badge/Engine-SymPy-3B5526)
![Tests](https://img.shields.io/badge/Tests-1%2C546%20passing-brightgreen)
![Milestone](https://img.shields.io/badge/Status-Milestone%201%20Complete%20(v0.1)-brightgreen)

</div>

---

## Overview

**MathBridge AI** is designed to help students solve mathematical problems—from algebra to calculus—with **clear step-by-step explanations** and **independent answer verification**, rather than just spitting out a final number.

**Development philosophy:** *"Build the mathematical brain first. Then build the eyes."*
Right now, **Milestone 1 (`Mathematics Solver v0.1`)** runs as a fast, verified terminal platform while the solver, step engine, and test suites are built out before adding handwriting recognition and Apple Shortcuts integration.

---

## Currently Supported Features

| Category | Examples | Highlights |
| :--- | :--- | :--- |
| **Expressions & Powers** | `3^2 + 4^2`, `(x + 2)^2` | Detects squares/powers, simplifies & expands |
| **Equations** | `2x + 4 = 10`, `x^2 + 5x + 6 = 0`, `x^3 + 3x^2 + 5x = 86` | Degree-aware labels (Linear, Quadratic, Cubic), factoring & quadratic formula steps |
| **Systems of Equations** | `xy = 6, x + y = 6`, `2x + y = 10, x - y = 2` | Automatic `xy` → `x·y` splitting, linear & nonlinear systems |
| **Equality Checks** | `3^2 + 4^2 = 5^2` | Verifies symbolic or numeric identities (`True` / `False`) |
| **Differentiation** | `diff x^3 * sin(x)`, `d/dx e^(2x)`, `diff (x^2 + 1)^4` | Product, Quotient, Chain, Power, Trig, Inverse Trig, Exp/Log rules + numerical verification |
| **Partial Differentiation** | `partial x^2*y + y^3`, `partial x^3*y^2 wrt x, y` | Single-variable, full gradient (`∂f/∂x, ∂f/∂y`), and mixed higher-order partials |
| **Integration** | `integrate x*cos(x)`, `integrate 2x*cos(x^2)`, `integrate sin(x) from 0 to pi` | Indefinite & definite, u-substitution, integration by parts (LIATE), FTC + derivative verification |
| **Clean Formatting** | `√`, `∛`, `²`, `³`, `≈` | Readable Unicode math output + decimal approximations for complex/radical roots |

---

## Example Terminal Session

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

## Project Architecture

```text
MathBridge/
├── mathbridge/
│   ├── main.py                  # Interactive terminal CLI entry point
│   ├── parser/                  # Expression & command parsing (SymPy transformations)
│   ├── classifier/              # Problem type & polynomial degree detection
│   ├── solver/                  # Symbolic solving engine (SymPy)
│   ├── steps/                   # Step-by-step tutor + Unicode math formatter
│   └── verification/            # Independent root substitution & finite-difference checks
├── tests/                       # 1,546 automated pytest cases (algebra, differentiation, partial, integration)
└── requirements.txt             # Minimal Python dependencies (sympy, pytest)
```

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

- [x] **v0.1 Foundation:** Modular pipeline (`parser → classifier → solver → steps → verification`)
- [x] **Algebra & Systems:** Expressions, squares, linear/quadratic/cubic equations, 2-variable systems + 200 tests
- [x] **Differentiation:** Power, Product, Quotient, Chain, Trig, Inverse Trig, Exp/Log rules + 500 progressive tests
- [x] **Partial Differentiation:** Single, gradient, and mixed higher-order partials + 200 tests
- [x] **Milestone 1 Complete — Integration:** Indefinite & definite integration, u-substitution, integration by parts, derivative verification
- [ ] **Milestone 2:** Handwriting Recognition (image preprocessing + math OCR / LaTeX)
- [ ] **Milestone 3:** End-to-End Pipeline (Image → Recognition → Solver → Verification)
- [ ] **Milestone 4:** FastAPI Backend & Structured JSON API
- [ ] **Milestone 5–6:** iPad & Apple Notes Shortcut Integration (MathBridge AI v1.0)
