<div align="center">

<img src="docs/assets/mathbridge-hero.svg" width="100%" alt="MATHBRIDGE AI — From Mathematical Notation to Verified Computation. A catenary drawn as a bridge cable over a coordinate grid, its hangers forming a Riemann sum.">

**MathBridge AI solves algebra, calculus, linear algebra and differential equations step by step,<br>and checks every answer independently before reporting it.**

*Build the mathematical brain first. Then build the eyes.*

Created and led by **Priyansh Tiwari** · developed with **Jaivardhan Singh** · [project leadership](#project-leadership--contributors)

![Tests](https://img.shields.io/badge/tests-6%2C175%20passing%20%C2%B7%20cf4fc0a-0EA5C6?labelColor=0B1526)
![Python](https://img.shields.io/badge/Python-3.13-60A5FA?labelColor=0B1526&logo=python&logoColor=F8FAFC)
![Safe parser](https://img.shields.io/badge/safe%20parser-standalone-94A3B8?labelColor=0B1526)

**[Quickstart](#quickstart)** · **[Capabilities](#mathematical-capabilities)** · **[Showcase](#mathematical-showcase)** · **[Architecture](#architecture)** · **[Metrics](#engineering-metrics)** · **[Roadmap](#roadmap)**

</div>

## At a glance

| | Status |
| :--- | :--- |
| **Mathematics application** | **Working.** A terminal application that parses a command, classifies the problem, solves it with SymPy, explains the method step by step, verifies the answer and draws 2D/3D graphs. |
| **Safe mathematical parser** | **Built, standalone.** An allowlist parser (tokenizer → Pratt grammar → immutable AST → resource guards → explicit SymPy construction) with 3,363 tests. It is not yet used by the application. |
| **Handwriting pipeline** | **Partly built.** Image preprocessing and LaTeX translation exist; the OCR model does not yet. |
| **API and Apple integration** | **Planned.** FastAPI backend, iPad workflow and Apple Notes. |

> [!WARNING]
> The application still parses input with the legacy SymPy `parse_expr` parser, which is not safe for untrusted
> input. Run it locally; do not expose it as a network service. [Why](#current-limitations)

## Quickstart

```bash
git clone https://github.com/jaivardhansingh0502/MathBridge.git
cd MathBridge
python3 -m venv .venv && source .venv/bin/activate    # Windows: see below
pip install -r requirements.txt
python -m mathbridge.main                             # MathBridge > integrate x*cos(x)
```

<details>
<summary><b>Windows (PowerShell)</b>, tests and environment variables</summary>

<br>

```powershell
git clone https://github.com/jaivardhansingh0502/MathBridge.git
cd MathBridge
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m mathbridge.main
```

```bash
python -m pytest tests/test_parser_*.py -q    # parser suites (seconds)
python -m pytest                              # full regression suite (several minutes)
```

| Variable | Default | Effect |
| :--- | :--- | :--- |
| `MATHBRIDGE_GRAPH_DIR` | `graphs/` | Folder for generated PNG plots (`graphs/` is git-ignored) |
| `MATHBRIDGE_AUTO_PLOT` | `1` | Set to `0` for text-only output from `solve_text()`, without integral plots |

To keep generated plots out of the working tree while testing:
`MATHBRIDGE_GRAPH_DIR="$(mktemp -d)" python -m pytest` (macOS / Linux) or
`$env:MATHBRIDGE_GRAPH_DIR = "$env:TEMP\mathbridge-graphs"; python -m pytest` (PowerShell).

</details>

---

## Engineering metrics

<img src="docs/assets/engineering-dashboard.svg" width="100%" alt="Engineering dashboard at merged commit cf4fc0a, 19 December 2026: 6,175 passing tests; 2,812 original application tests; 3,363 safe-parser tests; 356 multiple-integral parser tests; 119.6 percent growth over the baseline. The current suite is the unchanged 2,812-test baseline plus 3,363 parser tests. Parser tests by file: golden corpus 1,592; multiple integrals 356; matrices 356; LaTeX wrapper 337; grammar 200; ODEs 170; command layer 154; security 75; hardening 51; limits 46; decimal zero 26.">

All figures come from the full regression run at merged commit `cf4fc0a` (19 Dec 2026, 0 failures). Growth is
3,363 ÷ 2,812 = 119.6 %; the 2,812 original tests are unchanged. A test count measures the size of the
regression suite, not mathematical accuracy, code coverage or production reliability.

---

## Mathematical capabilities

**Application**: what the terminal application does today. **Safe parser**: what the standalone safe
parser can already *parse* (it does not solve).
● supported ◐ partial ○ not yet — not applicable

| Capability | Example input | Application | Safe parser |
| :--- | :--- | :---: | :---: |
| Symbolic algebra and identities | `(x + 2)^2` · `3^2 + 4^2 = 5^2` | ● | ● |
| Polynomial equations | `x^3 + 3x^2 + 5x = 86` | ● | ● |
| Linear and nonlinear systems | `xy = 6, x + y = 6` | ● | ● |
| Differentiation | `diff x^3 * sin(x)` · `d/dx e^(2x)` | ● | ● |
| Partial differentiation | `partial x^3*y^2 wrt x, y` | ● | ● |
| Indefinite and definite integration | `integrate x*cos(x)` · `integrate sin(x) from 0 to pi` | ● | ◐ <sup>1</sup> |
| Multiple integrals | `double integrate x*y from x = 0 to y, y = 0 to 1` | ● | ◐ <sup>2</sup> |
| Limits | `limit sin(x)/x as x -> 0` · `limit 1/x as x -> 0+` | ● | ● |
| Taylor and Maclaurin series | `taylor ln(x) around x = 1 order 4` | ● | ○ |
| Ordinary differential equations | `y'' + y = 0, y(0) = 1, y'(0) = 0` | ● | ◐ <sup>3</sup> |
| Matrix computation | `det [[1, 2], [3, 4]]` · `inv [4, 7; 2, 6]` | ● | ◐ <sup>4</sup> |
| Linear algebra | `eigenvalues [[2, 1], [1, 2]]` · `solve [[2, 1], [1, 3]] * x = [[5], [5]]` | ● | ● |
| 2D graphing | `plot sin(x), cos(x) from -pi to pi` | ● | ○ |
| 3D visualization | `plot3d sin(x)*cos(y) from -pi to pi` | ● | ○ |
| LaTeX input | `\frac{d}{dx} x^{3}` | ◐ <sup>5</sup> | ◐ <sup>6</sup> |
| Step-by-step explanations | every solve command | ● | — |
| Answer verification | every solve command | ● <sup>7</sup> | — |

<sup>1</sup> Single integrals with plain bounds; named bounds (`from x = 0 to 1`) not yet.<br>
<sup>2</sup> Indefinite multiple integrals with explicit variables (step 4B-1). Definite multiple integrals are checked statically and rejected as *not supported yet* (step 4B-2).<br>
<sup>3</sup> Single ODEs with initial conditions; not yet ODE systems, `dy/dx(0)` or separable form `dy = x dx`.<br>
<sup>4</sup> All listed operations except `A^-1` and implicit products such as `2[[1]]`.<br>
<sup>5</sup> Library function `latex_to_mathbridge`; not a CLI input mode.<br>
<sup>6</sup> Not yet `\iint`, repeated `\int`, `\text`, `\pm`, inequalities or `cases`.<br>
<sup>7</sup> Mathematical checks for solve commands; for graphs the check confirms only that a valid PNG with plotted points was written.

The safe command layer expects an explicit command word, for example `solve xy = 6, x + y = 6`.

<details>
<summary><b>Command cheatsheet</b></summary>

- **Equations:** `2x + 4 = 10` · `x^2 + 5x + 6 = 0` · `x^3 + 3x^2 + 5x = 86`
- **Systems:** `xy = 6, x + y = 6` · `2x + y = 10, x - y = 2`
- **Equality checks:** `3^2 + 4^2 = 5^2`
- **Differentiation:** `diff x^3 * sin(x)` · `d/dx (x^2 + 1)^4` · `diff t^2 wrt t`
- **Partial differentiation:** `partial x^2*y + y^3` · `del/del x sin(xy)` · `partial x^3*y^2 wrt x, y`
- **Integration:** `integrate x*cos(x)` · `integrate 2x * cos(x^2) dx` · `integrate sin(x) from 0 to pi`
- **Double integration:** `double integrate x*y` · `integrate x*sin(y) dx dy` · `double integrate 1 from x = 0 to 1, y = 0 to sqrt(1 - x^2)`
- **Triple and multiple integration:** `triple integrate x*y*z` · `triple integrate x*y*z from x = 0 to 1, y = 0 to 1 - x, z = 0 to 1 - x - y` · `quadruple integrate x*y*z*w`
- **Limits and series:** `limit sin(x)/x as x -> 0` · `limit 1/x as x -> 0+` · `taylor sin(x) order 6` · `taylor ln(x) around x = 1 order 4`
- **ODEs:** `y' + 2y = 0, y(0) = 3` · `y'' + y = 0, y(0) = 1, y'(0) = 0` · `dy/dx = 3*x^2`
- **Matrices:** `det [[1, 2], [3, 4]]` · `inv [4, 7; 2, 6]` · `rref [[1, 2, 3], [2, 4, 6]]` · `eigenvalues [[2, 1], [1, 2]]` · `solve [[2, 1], [1, 3]] * x = [[5], [5]]`
- **2D and 3D graphing:** `plot sin(x)` · `plot sin(x), cos(x) from -pi to pi` · `plot3d sin(x)*cos(y) from -pi to pi` · `plot z = x^2 - y^2 from x = -3 to 3, y = -3 to 3`
- **Output:** readable Unicode (`√`, `∛`, `²`, `³`) with decimal approximations (`≈`) for radical and complex roots

</details>

---

## Mathematical showcase

Six domains, one representative problem each. Inputs and results are real application output at commit
`cf4fc0a`. The full terminal sessions are reproduced verbatim below.

| Domain | Problem and result | Input | Method | Verification |
| :--- | :--- | :--- | :--- | :--- |
| **Equation solving** | $xy = 6,\ x + y = 6 \;\Rightarrow\; (x, y) = (3 \mp \sqrt{3},\ 3 \pm \sqrt{3})$ | `xy = 6 , x + y = 6` | Substitution | Both pairs substituted back |
| **Calculus** | $\int x\cos x\,dx = x\sin x + \cos x + C$ | `integrate x*cos(x)` | Integration by parts (LIATE) | Derivative of result equals integrand |
| **Multiple integration** | $\int_0^1\int_0^{\sqrt{1-y^2}} xy\,dx\,dy = \frac{1}{8}$ | `double integrate x*y from x = 0 to sqrt(1 - y^2), y = 0 to 1` | Iterated integration | Numerical quadrature |
| **Differential equations** | $y'' + y = 0,\ y(0) = 1,\ y'(0) = 0 \;\Rightarrow\; y = \cos x$ | `y'' + y = 0, y(0) = 1, y'(0) = 0` | Constant-coefficient linear ODE | `checkodesol` and initial conditions |
| **Linear algebra** | $\begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}$: $\lambda = 3,\ 1$ | `eigenvalues [[2, 1], [1, 2]]` | Characteristic polynomial | $\det(A - \lambda I) \approx 0$ |
| **Visualization** | $z = \sin x \cos y$ on $[-\pi, \pi]^2$ | `plot3d sin(x)*cos(y) from -pi to pi` | 90 × 90 surface mesh with contours | Output check only ([image](#visualization-gallery)) |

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

<details>
<summary><b>Calculus sessions</b>: exponential cancellation · product rule · double integral · limit · Maclaurin series</summary>

<br>

**Exponential cancellation**: $\int e^{x}(\tan x + \sec^2 x)\,dx = e^{x}\tan x + C$, via
$\int e^{kx}(k f + f')\,dx = e^{kx} f + C$.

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

**Product rule**: $\frac{d}{dx}[x^3 \sin x] = x^2(x\cos x + 3\sin x)$, checked against finite differences.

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

**Double integral** over the quarter disc; inner integral $y(1 - y^2)/2$, outer integral $1/8$.

```text
MathBridge > double integrate x*y from x = 0 to sqrt(1 - y^2), y = 0 to 1
Detected : Definite Double Integration
Method   : Iterated Definite Double Integration
Steps    :
  1. Set up iterated definite double integral: ∫[0..1] ∫[0..√(1 - y²)] (x · y) dx dy
  2. Step 1 (Inner integral wrt x from 0 to √(1 - y²)): y · (1 - y²) / 2
  3. Step 2 (Outer integral wrt y from 0 to 1): 1 / 8
Answer   : ∫[0..1] ∫[0..√(1 - y²)] (x · y) dx dy = 1 / 8
Verified : True
```

**Limit**: $\lim_{x \to 0} \frac{\sin x}{x} = 1$ from both sides, checked numerically near the point.

```text
MathBridge > limit sin(x)/x as x -> 0
Detected : Limit Evaluation
Method   : Algebraic / L'Hôpital Limit Evaluation
Steps    :
  1. Evaluate limit: lim[x → 0] (sin(x) / x)
  2. Left-hand limit (x → 0⁻): 1
  3. Right-hand limit (x → 0⁺): 1
  4. Result: 1
Answer   : lim[x → 0] (sin(x) / x) = 1
Verified : True
```

**Maclaurin series**: $\cos x = 1 - \frac{x^2}{2} + \frac{x^4}{24} + O(x^5)$, checked by matching derivatives at 0.

```text
MathBridge > taylor cos(x) degree 4
Detected : Maclaurin Series Expansion
Method   : Maclaurin Series Expansion
Steps    :
  1. Expand cos(x) around x = 0 up to O(x^5) using Σ f^(k)(0)/k! · x^k
  2. Order k=0: f^(0)(0) = 1
  3. Order k=2: f^(2)(0) = -1
  4. Order k=4: f^(4)(0) = 1
  5. Polynomial: x^4 / 24 - x² / 2 + 1
Answer   : x^4 / 24 - x² / 2 + 1 + O(x^5)
Verified : True
```

</details>

<details>
<summary><b>Algebra, ODE and linear-algebra sessions</b>: nonlinear system · quadratic · initial-value problem · eigenvalues</summary>

<br>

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

```text
MathBridge > x^2 + 5x + 6 = 0
Detected : Quadratic Equation
Method   : Quadratic Factoring
Steps    :
  1. Start with the equation: x² + 5x + 6 = 0
  2. Write in standard form (ax² + bx + c = 0): x² + 5x + 6 = 0  (a=1, b=5, c=6)
  3. Factor the quadratic expression: (x + 2)(x + 3) = 0
  4. Set each factor equal to 0 and solve for x
  5. Roots: x = -3, -2
Factored : (x + 2)(x + 3) = 0
Answers  :
  1. x = -3
  2. x = -2
Verified : True
```

```text
MathBridge > y'' + y = 0, y(0) = 1, y'(0) = 0
Detected : 2nd-Order Differential Equation (IVP)
Method   : ODE Solver (Nth Linear Constant Coeff Homogeneous)
Steps    :
  1. Differential equation (order 2): y(x) + Derivative(y(x), (x, 2)) = 0
  2. Recognized ODE type: Nth Linear Constant Coeff Homogeneous
  3. Apply initial condition(s): y(0) = 1, y'(0) = 0
  4. Solution: y(x) = cos(x)
Answer   : y(x) = cos(x)
Verified : True
```

```text
MathBridge > eigenvalues [[2, 1], [1, 2]]
Detected : Matrix Eigenvalues
Method   : Characteristic Polynomial Eigenvalues
Steps    :
  1. Input matrix (2×2): [2, 1; 1, 2]
  2. Form characteristic polynomial det(A - λI) = λ² - 4 · λ + 3 = 0
  3. Solve for λ: 3 (mult 1), 1 (mult 1)
Answer   : λ = 3 (mult 1),  λ = 1 (mult 1)
Verified : True
```

</details>

---

## Visualization gallery

Real output of the application's Matplotlib graphing module, stored in [`docs/graphs/`](docs/graphs/). Each
caption gives the command that produced the image.

#### Multivariable and three-dimensional

<table>
<tr>
<td colspan="2" align="center">
<img src="docs/graphs/10_double_integral_region_3d.png" width="100%" alt="Left: the quarter-disc integration region in the xy-plane. Right: the surface z = x·y above it. Title: the double integral of x·y equals 1/8.">
<br><b>Double-integral region and surface</b> · auto-plot<br><sub><code>double integrate x*y from x = 0 to sqrt(1 - y^2), y = 0 to 1</code></sub>
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<img src="docs/graphs/12_surface_3d_sin_cos.png" width="100%" alt="3D surface mesh of z = sin(x)·cos(y) over x and y from −π to π, with contour lines projected beneath it">
<br><b>Three-dimensional surface</b><br><sub><code>plot3d sin(x)*cos(y) from -pi to pi</code></sub>
</td>
<td width="50%" align="center" valign="top">
<img src="docs/graphs/11_triple_integral_volume.png" width="100%" alt="3D tetrahedral integration volume bounded by x = 0, y = 0, z = 0 and x + y + z = 1">
<br><b>Triple-integral volume</b> · auto-plot<br><sub><code>triple integrate x*y*z from x = 0 to 1, y = 0 to 1 - x, z = 0 to 1 - x - y</code></sub>
</td>
</tr>
</table>

#### Calculus and approximation

<table>
<tr>
<td width="33%" align="center" valign="top">
<img src="docs/graphs/09_definite_integral_area.png" width="100%" alt="Shaded area under sin(x) from 0 to π">
<br><b>Definite-integral area</b><br><sub><code>integrate sin(x) from 0 to pi</code></sub>
</td>
<td width="33%" align="center" valign="top">
<img src="docs/graphs/03_taylor_approximation.png" width="100%" alt="sin(x) and its cubic Taylor approximation x − x³/6 on [−3, 3]">
<br><b>Taylor approximation</b><br><sub><code>plot sin(x), x - x^3/6 from -3 to 3</code></sub>
</td>
<td width="33%" align="center" valign="top">
<img src="docs/graphs/04_damped_oscillation.png" width="100%" alt="Damped oscillation e^(−0.2x)·cos(4x) on [0, 10]">
<br><b>Damped oscillation</b><br><sub><code>plot exp(-0.2*x)*cos(4*x) from 0 to 10</code></sub>
</td>
</tr>
</table>

#### Asymptotic and singular behaviour

<table>
<tr>
<td width="33%" align="center" valign="top">
<img src="docs/graphs/05_rational_asymptotes.png" width="100%" alt="Rational function 1/(x² − 1) with vertical asymptotes at x = −1 and x = 1">
<br><b>Rational asymptotes</b><br><sub><code>plot 1/(x^2 - 1) from -4 to 4</code></sub>
</td>
<td width="33%" align="center" valign="top">
<img src="docs/graphs/06_rapid_singularity.png" width="100%" alt="sin(1/(x − 2)) oscillating rapidly near the singularity at x = 2">
<br><b>Essential singularity</b><br><sub><code>plot sin((x - 2)^(-1))</code></sub>
</td>
<td width="33%" align="center" valign="top">
<img src="docs/graphs/01_steep_polynomial.png" width="100%" alt="Degree-six polynomial x⁶ − 5x⁴ + 4x² framed around its roots">
<br><b>Steep polynomial</b><br><sub><code>plot x^6 - 5x^4 + 4x^2</code></sub>
</td>
</tr>
</table>

#### Elementary function families

<table>
<tr>
<td width="33%" align="center" valign="top">
<img src="docs/graphs/02_trig_multi_curve.png" width="100%" alt="sin(x) and cos(x) on [−2π, 2π]">
<br><b>Trigonometric functions</b><br><sub><code>plot sin(x), cos(x) from -2*pi to 2*pi</code></sub>
</td>
<td width="33%" align="center" valign="top">
<img src="docs/graphs/07_circle_radicals.png" width="100%" alt="Upper and lower semicircles ±√(25 − x²) forming a circle of radius 5">
<br><b>Radical curves</b><br><sub><code>plot sqrt(25 - x^2), -sqrt(25 - x^2) from -5 to 5</code></sub>
</td>
<td width="33%" align="center" valign="top">
<img src="docs/graphs/08_exp_and_ln.png" width="100%" alt="e^x and ln(x) on [0.1, 4], reflections of each other in y = x">
<br><b>Exponential and logarithm</b><br><sub><code>plot e^x, ln(x) from 0.1 to 4</code></sub>
</td>
</tr>
</table>

---

## Architecture

Three separate views. Solid blue is built and used by the application, solid cyan is built but standalone, and
dashed grey is planned.

<img src="docs/assets/architecture-current.svg" width="100%" alt="Diagram A, current symbolic application. Typed command, then legacy parser (parse_expr-based), classifier and SymPy solver. The solver feeds graphing, which writes a PNG, and the step generator; steps go to the verifier and then the result. OpenCV image preprocessing and the LaTeX translator exist as library modules outside the command loop.">

<details>
<summary><b>Implementation map: current application</b></summary>

| Stage | Module | Entry point |
| :--- | :--- | :--- |
| CLI | `mathbridge/main.py` | `main()`, `solve_text(user_input)` |
| Legacy parser | `parser/expression_parser.py`, `parser/matrix_parser.py` | `parse_math_input` |
| Classifier | `classifier/problem_classifier.py` | `classify_problem` |
| Solver | `solver/basic_solver.py`, `solver/matrix_solver.py` | `solve_basic_problem` |
| Steps | `steps/step_generator.py`, `steps/formatter.py` | `generate_steps` |
| Verifier | `verification/verifier.py` | `verify_solution` |
| Graphing | `graphing/plotter.py`, `graphing/integral_plotter.py` | `plot_expressions`, `plot_surface_3d`, `plot_integral` |
| Library only | `preprocessing/image_cleaner.py`, `recognition/latex_translator.py` | `clean_math_image`, `latex_to_mathbridge` |

</details>

<img src="docs/assets/architecture-safe-parser.svg" width="100%" alt="Diagram B, standalone safe mathematical parser. LaTeX input passes the LaTeX guard into the parser entry points; text input goes directly to one entry point chosen by the caller. Every route runs the core pipeline: tokenizer, Pratt grammar, immutable AST, static guards and builder, producing a typed result. Any stage can reject the input with a typed error. There is no fallback to the legacy parser.">

<details>
<summary><b>Implementation map: safe parser</b></summary>

| Layer | Module | Entry point | Result |
| :--- | :--- | :--- | :--- |
| Expressions, equations | `parser/builder.py` | `parse_safe_expression`, `parse_safe_equation` | SymPy expression(s) |
| Commands | `parser/commands.py` | `parse_safe_command` | `SafeCommand` |
| ODEs | `parser/ode.py` | `parse_safe_ode` | `SafeODE` |
| Matrices | `parser/matrices.py` | `parse_safe_matrix_command`, `parse_safe_matrix` | `SafeMatrixCommand`, matrix |
| LaTeX | `parser/latex.py` | `parse_safe_latex` | `SafeLatexResult` |
| Core | `parser/tokenizer.py`, `grammar.py`, `limits.py`, `builder.py` | used by every layer | — |

</details>

<img src="docs/assets/architecture-target.svg" width="100%" alt="Diagram C, planned end-to-end system. Device: iPad and Apple Pencil, Apple Notes Shortcut (planned). Service: FastAPI (planned). Recognition: OpenCV preprocessing (built), OCR model and LaTeX confirmation by the user (planned). Reasoning: safe parser (built, standalone), solver selection and reasoning engine (planned), SymPy reference (built), verification of answers and steps (planned). Explanation: personalised wording (planned). The verified solution returns through the API.">

In view C, *verification* is drawn as planned because the target verifier checks every step of a reasoning
trace. Today's verifier (view A) checks final answers only.

---

## Safe parser engineering

The legacy parser passes user text to SymPy's `parse_expr`, which interprets Python syntax. The 02A audit
found it on all 27 input paths of the application. The replacement is built so that **user text is never
interpreted as code**. It can only produce mathematical objects from a fixed vocabulary, and every parsing
stage has a bounded cost. It is complete as standalone modules with 3,363 tests, but **it is not yet
integrated, so the application is not yet protected by it.**

**Five stages, each stricter than the last**

1. **Tokenizer**: every character is matched against fixed tables of functions (`sin`, `ln`, `sqrt`, …),
   constants, Greek letters and operators. Unicode forms (`π`, `·`, `²`, `√`) are normalised through the same
   tables. Unknown words are rejected with a hint, never split silently.
2. **Pratt grammar**: precedence climbing with explicit binding powers and a depth limit. Ambiguous notation
   (`e^2x`, `x^2y`, `1/2x`, `sin x/2`) is rejected with a suggested rewrite rather than guessed.
3. **Immutable AST**: frozen node types (`Number`, `Symbol`, `Constant`, `Sum`, `Product`, `Power`,
   `Factorial`, `Call`). All analysis happens on data that cannot execute.
4. **Static guards**: sizes are estimated from the tree *before* anything is computed, so `9^9^9` is
   rejected without arithmetic.
5. **Builder**: each node type maps to one allowlisted SymPy constructor, and results are re-checked. There is
   no `eval`, `exec`, `parse_expr`, string `sympify`, attribute access or indexing on user data.

**Input layers.** The *command layer* splits clauses (`from`, `to`, `as`, `wrt`, `dx`) at bracket depth 0 and
parses every part safely. The *ODE layer* turns `y'`, `y''` and `dy/dx` into placeholder tokens before parsing.
The *matrix layer* checks shape before entries and estimates the cost of every matrix operation before running
it. The *LaTeX guard* checks raw LaTeX, translates it, then cross-checks the translation against the original
(bounds, differentials, derivative order and partial-derivative order). Each request gets its own parser
objects, with no shared mutable state.

| Resource guard | Default (provisional, `ParserLimits`) |
| :--- | :--- |
| Input length · tokens · nesting depth | 1,000 characters · 300 tokens · depth 30 |
| Number literals · exponents · exact results | ≤ 50 digits · ≤ 100 · ≤ 1,000 digits |
| Matrices | numeric ≤ 8×8, symbolic ≤ 4×4, ≤ 10 per input, `A^n` with 0 ≤ n ≤ 10 |
| Integration order | ≤ 6 integrals, checked before the integrand is parsed |
| Commands and ODEs | ≤ 10 equations, ≤ 10 variables, derivative and ODE order ≤ 10 |
| LaTeX | ≤ 2,000 characters, ASCII only, nesting ≤ 20, ≤ 100 commands, command allowlist |

**Shared token budgets** are implemented for matrix inputs (entries and outer text share one budget) and for
multiple integrals (integrand, bounds and variables share one budget). Single integrals keep per-part limits.

**What it does not bound.** The parser bounds *parsing*, not *solving*. `(x+1)^100` is a valid expression,
and the solver has no CPU, time or memory limit yet; that needs an isolated worker process (task 02C, planned).

<details>
<summary><b>Real safe-parser responses</b> (reproduced from the current code)</summary>

```text
parse_safe_command("integrate x*sin(y) dx dy")
→ SafeCommand(operation='multi_integrate', expression=x*sin(y), variables=(x, y), …)

parse_safe_command("double integrate x*y")
→ AmbiguousNotationError: Say the integration variables in order, innermost first,
  e.g. '... dx dy' or '... wrt x, y'

parse_safe_command("double integrate x*y from x = 0 to 1, y = 0 to 2")
→ MathSyntaxError: Definite multiple integrals (with 'from ... to ...') are not supported yet

parse_safe_command("integrate x from 0 to 9^9^9")
→ LimitExceededError: Exponent is too large (limit is 100).

parse_safe_expression("x^2y")
→ AmbiguousNotationError: A power followed directly by a letter is ambiguous (e.g. e^2x or x^2y):
  write e^(2x) or (e^2)x (at position 4)

parse_safe_expression("velocity")
→ MathSyntaxError: Unknown word 'velocity'. Use single-letter variables and write products
  with '*' (e.g. x*y*z*w) (at position 1)
```

</details>

---

## Reliability and testing

- **Application regression**: 2,812 cases across every solver domain, graphing, preprocessing and LaTeX
  translation, with expected values derived independently of the code under test (for example hand-derived
  antiderivatives and textbook result families).
- **Golden-corpus compatibility**: 1,592 cases compare safe-parser results with recorded legacy-parser
  results, so every intentional difference is explicit.
- **Parser units and routes**: tokenizer, grammar, AST shape, and the command, ODE, matrix, LaTeX and
  multiple-integral layers.
- **Resource boundaries**: limits tested at and around their thresholds, including shared token budgets.
- **Malformed input**: typed errors with positions and hints, including exact hint wording.
- **Adversarial input**: harmless, isolated payloads; potentially hanging inputs run in a subprocess with a
  timeout; 3,000-input fuzz runs for the matrix and multiple-integral layers.
- **Review**: recorded security-review rounds with fixes for the parser milestones; step 4B-1 also passed an
  independent Codex review.

No CI pipeline, coverage report or performance benchmark is published yet.

<details>
<summary><b>Test inventory</b> (collected at <code>cf4fc0a</code>)</summary>

<br>

**Original application suite: 2,812**

| Test file | Scope | Cases |
| :--- | :--- | ---: |
| `tests/test_200_equations.py` | Linear, quadratic, systems, squares and equality checks | 201 |
| `tests/test_500_differentiation.py` | 10 progressive difficulty levels (constants to nested chains) | 501 |
| `tests/test_200_partial_differentiation.py` | Single partials, 2D/3D gradients, trig/exp/log and mixed partials | 201 |
| `tests/test_600_integration.py` | 12 textbook calculus families (indefinite and definite) | 601 |
| `tests/test_integration.py` | Core, special-function, definite and 100 user benchmark integration cases | 114 |
| `tests/test_500_double_integration.py` | 10 tiers of indefinite, rectangular and variable-bound double integrals | 501 |
| `tests/test_double_integration.py` | Core indefinite, rectangular, circular and float-quadrature double integrals | 11 |
| `tests/test_multi_integration.py` | Triple, quadruple, 5-fold, tetrahedral and spherical-octant volumes | 211 |
| `tests/test_matrix.py` | Random float and symbolic matrix tests (`det`, `inv`, `rref`, eigen, `Ax = b`) | 213 |
| `tests/test_graphing.py` | 2D single/multi-curve plots, domain gaps, asymptotes, validation and PNG output | 112 |
| `tests/test_3d_graphing.py` | 3D surface mesh and contour plots (`plot3d`, `graph3d`, `plot z = ...`) | 16 |
| `tests/test_integral_plotting.py` | Auto-generated area, 2D region / 3D surface and 3D volume plots | 9 |
| `tests/test_limits_and_series.py` | Two-sided, one-sided, infinite and DNE limits; Taylor/Maclaurin expansions | 25 |
| `tests/test_ode.py` | 1st/2nd/higher-order ODEs, IVPs and `checkodesol` verification | 16 |
| `tests/test_preprocessing.py` | OpenCV clean-up (dark-mode inversion, RGBA on white, dust trim, padding) | 5 |
| `tests/test_latex_translator.py` | End-to-end LaTeX translation and solve verification | 33 |
| `test_basic_platform.py`, `test_steps.py`, `test_system_equations.py`, `test_formatting_and_cubic.py`, `test_differentiation.py`, `test_partial_differentiation.py`, `test_setup.py` | Core unit, formatting, validation and edge cases | 42 |

**Standalone safe-parser suite: 3,363**

| Test file | Scope | Cases |
| :--- | :--- | ---: |
| `tests/test_parser_golden.py` | Compatibility with recorded legacy-parser results | 1,592 |
| `tests/test_parser_multi_integral.py` | Indefinite multiple integrals, bound lists, budgets, adversarial and fuzz inputs | 356 |
| `tests/test_parser_matrix.py` | Matrix literals and commands, pre-operation guards, placeholder collisions, fuzz | 356 |
| `tests/test_parser_latex.py` | Raw LaTeX checks, translation cross-checks, routing | 337 |
| `tests/test_parser_grammar.py` | Tokenizer and Pratt grammar, AST shape, ambiguity rules | 200 |
| `tests/test_parser_ode.py` | Derivative notation, initial conditions, partial derivatives | 170 |
| `tests/test_parser_commands.py` | solve, integrate, differentiate, limit command layer | 154 |
| `tests/test_parser_security.py` | Code-execution and attribute-access payloads (harmless, isolated) | 75 |
| `tests/test_parser_hardening.py` | Potentially expensive inputs in a subprocess with timeout | 51 |
| `tests/test_parser_limits.py` | `ParserLimits` thresholds and validation | 46 |
| `tests/test_parser_decimal_zero.py` | Float magnitude checks for decimal zero | 26 |

</details>

---

## Research and development

> [!NOTE]
> **Mathematical Reasoning Engine v1.0** is an ongoing research objective. **No engine code exists in the
> repository yet.** Today, symbolic results come from SymPy, with MathBridge's own rule detection (for example
> LIATE, exponential cancellation and degree-aware equation labels) layered on top for explanations.

The design principle is a strict separation of concerns: **results are computed and verified
deterministically, and AI is used for perception and language, never as the source of an answer.**

| Concern | Responsibility | Today | Target |
| :--- | :--- | :--- | :--- |
| **Deterministic computation** | Produce results | SymPy solver | Reasoning engine with SymPy as reference and fallback |
| **Rule-based reasoning** | Choose and justify methods | Rule names emitted as steps | Rewrite rules as first-class objects, applied and recorded |
| **Symbolic verification** | Prove a result exact | Re-derivation, substitution, `checkodesol` | Check every step of a solution trace |
| **Numerical verification** | Independent cross-check | Finite differences, quadrature, limit sampling | Error-bounded numerical methods |
| **OCR recognition** | Read handwriting into LaTeX | Preprocessing only | Evaluated and fine-tuned model, confirmed by the user |
| **Personalised explanations** | Adapt wording to the learner | Fixed step text | Language-model wording over a verified trace |

<details>
<summary><b>Engine v1.0 research objectives</b></summary>

| Area | Implemented today | Research objective |
| :--- | :--- | :--- |
| Custom algorithms | Pattern rules for selected integrals and derivatives | Own implementations of core algorithms with explicit preconditions |
| Algebraic transformations | SymPy simplification, factoring, expansion | Step-wise transformations with a justification per rewrite |
| Equation solving | SymPy solving with degree-aware explanations | Method selection (factoring, formula, substitution, elimination) by the engine |
| Matrix and vector operations | SymPy matrices with residual verification | Exact and numerical linear algebra with stability-aware method choice |
| Calculus and numerical methods | SymPy calculus; numerical checks for verification | Own differentiation and integration strategies; numerical methods with error estimates |
| Intelligent solver selection | Rule-based classifier picks the problem type | Choose between engine methods and the SymPy reference per problem |
| Structured solution traces | Human-readable step text | Machine-checkable trace: state, rule and justification per step |
| Benchmark evaluation | 2,812-case application regression suite | Curated benchmark with accuracy reported by topic |

</details>

**Handwriting and integration plan.** Handwritten mathematics → image preprocessing (**built**) → OCR model →
LaTeX → user confirmation → safe parsing (**built, standalone**) → solving → verification. The OCR work is
planned in four steps: evaluate pretrained mathematical-OCR models, prepare a handwriting dataset, run
fine-tuning experiments, and benchmark recognition. A FastAPI service (`POST /solve`, `POST /solve-image`)
and an Apple Notes Shortcut will connect the iPad. No model has been trained, no recognition accuracy has been
measured, and nothing is deployed.

---

## Roadmap

| State | Milestone |
| :--- | :--- |
| **Completed** | Symbolic mathematics platform (Milestone 1, `v0.1`): algebra, systems, derivatives, partials, integrals, multiple integrals, limits, series, ODEs, matrices, steps, verification |
| **Completed** | 2D and 3D visualization with integral auto-plots; image preprocessing (2.1); LaTeX translation (2.2) |
| **Completed** | Parser security audit of 27 input paths (02A); standalone safe parser (PR #1); command layer (PR #2); ODE parsing and decimal-zero fix (PR #3); matrix parser (PR #4); LaTeX wrapper (PR #5) |
| **Completed** | Indefinite multiple integrals, step 4B-1 (PR #6, merged at `cf4fc0a`) |
| **Next** | Definite multiple integrals in the safe parser (step 4B-2), then LaTeX `\iint` and repeated `\int` |
| **In progress** | Remaining parser compatibility: `taylor`, graph commands, named bounds, ODE systems, `A^-1`, further LaTeX forms |
| **In progress** | Safe-parser integration into all 27 input paths, with per-path security tests and no fallback |
| **Planned** | Solver isolation: worker process with time and CPU limits (02C) |
| **Planned** | Mathematical Reasoning Engine v1.0 and step-level verification |
| **Planned** | OCR evaluation, dataset preparation and fine-tuning; personalised explanations |
| **Planned** | FastAPI backend; iPad and Apple Notes integration; production deployment |

---

## Current limitations

- **Computation is SymPy-based.** MathBridge adds classification, explanations and verification around it.
- **The application uses the legacy parser**, which is not safe for untrusted input. Use it locally only.
- **The safe parser is standalone.** It is not wired into the application and does not yet cover every
  application feature (see [capabilities](#mathematical-capabilities)).
- **Definite multiple integrals are not supported by the safe parser**; they are rejected with a clear message.
- **The solver has no resource limits yet.** Parser limits bound parsing only.
- **OCR, the FastAPI backend and Apple Notes integration are planned**, not built.
- **Passing tests do not prove correctness.** The suite checks the cases it contains, not every possible input.

---

## Developer guide

<details>
<summary><b>Repository structure</b></summary>

```text
MathBridge/
├── docs/
│   ├── HANDOFF.md               # Partner handoff, macOS setup and integration interfaces
│   ├── assets/                  # README identity, dashboard and architecture diagrams (SVG)
│   ├── tools/                   # generate_readme_assets.py: regenerates docs/assets/
│   └── graphs/                  # Sample 2D, 3D and integral PNG renders
├── mathbridge/
│   ├── main.py                  # Interactive CLI and solve_text()
│   ├── parser/
│   │   ├── expression_parser.py # Legacy parser (parse_expr), used by the application
│   │   ├── matrix_parser.py     # Legacy matrix parser, used by the application
│   │   ├── tokenizer.py         # Safe parser: allowlisted tokens
│   │   ├── grammar.py           # Safe parser: Pratt grammar → immutable AST
│   │   ├── limits.py            # Safe parser: ParserLimits and size checks
│   │   ├── builder.py           # Safe parser: allowlisted SymPy construction
│   │   ├── commands.py          # Safe command layer (incl. multiple integrals)
│   │   ├── ode.py               # Safe ODE and derivative parsing
│   │   ├── matrices.py          # Safe matrix parser
│   │   └── latex.py             # Safe LaTeX wrapper
│   ├── classifier/              # Problem type and polynomial degree detection
│   ├── solver/                  # Symbolic solving (SymPy): basic_solver, matrix_solver
│   ├── steps/                   # Step generator and Unicode formatter
│   ├── verification/            # Substitution, quadrature, ODE, limit and matrix checks
│   ├── graphing/                # 2D curves, 3D surfaces, integral plotters (Matplotlib)
│   ├── preprocessing/           # OpenCV image clean-up for handwritten mathematics
│   └── recognition/             # LaTeX → MathBridge command translator
├── tests/                       # 6,175 pytest cases (2,812 application + 3,363 parser)
└── requirements.txt
```

</details>

**Interfaces.** The entry points for the OCR, API and Apple work are documented in
[`docs/HANDOFF.md`](docs/HANDOFF.md): `clean_math_image`, `latex_to_mathbridge`, `parse_math_input` →
`classify_problem` → `solve_basic_problem` → `generate_steps` → `verify_solution`, `solve_text` and the plotting
functions. The safe parser exposes `parse_safe_expression`, `parse_safe_equation`, `parse_safe_command`,
`parse_safe_ode`, `parse_safe_matrix_command` and `parse_safe_latex`.

**Documentation assets.** The SVGs in `docs/assets/` are generated, not hand-edited. Run
`python docs/tools/generate_readme_assets.py` from the repository root to regenerate them, or add `--check` to
confirm they are up to date. The script needs Python 3.9 or newer and only the standard library. Its dashboard
figures are fixed to the verified `cf4fc0a` baseline; update them only after a new verified full test run.

**Technology**

| Layer | In use | Planned |
| :--- | :--- | :--- |
| Language and computation | Python (developed on 3.13) · SymPy ≥ 1.14 | Custom reasoning engine |
| Visualization and imaging | Matplotlib ≥ 3.10 (`Agg`) · OpenCV ≥ 4.10 · Pillow ≥ 11.0 | — |
| Testing and version control | pytest ≥ 9.0 · Git and GitHub pull requests | CI |
| AI | — | Mathematical OCR model (candidates in `HANDOFF.md`: ONNX math OCR, `rapid-latex-ocr`, a vision-language model); language model for explanation wording |
| Service and devices | — | FastAPI · iPad, Apple Pencil, Apple Shortcuts, Apple Notes |

**Contributing**

- Work on a feature branch (currently `priyansh-development`) and open a pull request into `main`. Nothing is
  pushed to `main` directly or merged without review.
- Keep changes small and independently testable, with Conventional Commit messages (`feat:`, `fix:`, `test:`,
  `refactor:`, `docs:`, `chore:`).
- Run focused tests for each change and the full suite before a pull request. Never weaken existing tests, and
  derive expected values independently.
- Parser rules: no `eval`, `exec`, `parse_expr` or string `sympify` on user input; allowlists, not blacklists;
  a size limit for every computation on untrusted input; no silent fallback to the legacy parser.
- Never commit `.venv/`, generated `graphs/`, caches, credentials or private data.

---

## Project leadership & contributors

<table>
<tr>
<td width="50%" valign="top">
<img src="https://github.com/Priyansh2006-pt.png?size=96" width="64" height="64" alt="GitHub avatar of Priyansh Tiwari" align="left">
&nbsp;<b>Priyansh Tiwari</b><br>
&nbsp;<sub>Project Creator, Project Lead & Lead Developer</sub><br>
&nbsp;<sub><a href="https://github.com/Priyansh2006-pt">@Priyansh2006-pt</a></sub>
<br clear="left">

**Concept and direction.** Originated the MathBridge AI concept and vision; leads the project's direction and
technical roadmap.

**Completed work.** Parser security audit of the application's 27 input paths. Safe-parser architecture:
tokenizer, Pratt grammar, immutable AST, resource validation and explicit builder. Safe command, ODE, matrix,
LaTeX and multiple-integral layers. Parser security engineering and adversarial testing. The 3,363 parser
regression tests. Pull requests #1–#6.

**Current and planned.** Leads the Mathematical Reasoning Engine v1.0 research (no engine code yet) and the
direction of the planned OCR, AI and Apple integration work.
</td>
<td width="50%" valign="top">
<img src="https://github.com/jaivardhansingh0502.png?size=96" width="64" height="64" alt="GitHub avatar of Jaivardhan Singh" align="left">
&nbsp;<b>Jaivardhan Singh</b><br>
&nbsp;<sub>Core Developer & Project Collaborator</sub><br>
&nbsp;<sub><a href="https://github.com/jaivardhansingh0502">@jaivardhansingh0502</a></sub>
<br clear="left">

**Completed work.** The foundational symbolic mathematics platform (Milestone 1): algebra and calculus,
multiple integration, linear algebra and differential equations; step generation and answer verification;
2D/3D mathematical visualization and integral plots; OpenCV image preprocessing; the LaTeX translator; the
original 2,812-test suite; and the partner handoff guide.
</td>
</tr>
</table>

<sub>Completed work is taken from the repository's commit history. Concept, leadership and future
responsibilities are as stated by the project lead.</sub>

---

<div align="center">

<img src="docs/assets/mathbridge-mark.svg" width="48" alt="MathBridge monogram">

<sub><b>MATHBRIDGE AI</b> · From Mathematical Notation to Verified Computation.</sub>

</div>
