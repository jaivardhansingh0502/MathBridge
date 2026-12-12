"""Generate student-friendly step-by-step explanations for solved math problems."""

from dataclasses import dataclass

from sympy import AccumBounds, Add, Function, Integral, Mul, Poly, Pow, cos, cot, csc, diff, exp, integrate, log, oo, sec, simplify, sin, tan

from mathbridge.classifier.problem_classifier import ProblemClassification
from mathbridge.parser.expression_parser import ParsedProblem
from mathbridge.solver.basic_solver import SolveResult, match_exp_cancellation, safe_real_diff
from mathbridge.steps.formatter import format_math


@dataclass(frozen=True)
class StepExplanation:
    """Method name and ordered explanation steps for a solved problem."""

    method: str
    steps: list[str]


def _linear_steps(problem: ParsedProblem, result: SolveResult) -> StepExplanation:
    """Generate steps for a 1-variable linear equation."""
    var = result.extra["variable"]
    diff_expr = simplify(problem.lhs - problem.rhs)
    poly = Poly(diff_expr, var)
    a, b = poly.all_coeffs()

    steps = [
        f"Start with the equation: {format_math(problem.lhs)} = {format_math(problem.rhs)}",
        f"Move all terms to one side: {format_math(diff_expr)} = 0",
    ]
    if b != 0:
        steps.append(f"Isolate the {var} term: {format_math(a * var)} = {format_math(-b)}")
    if a != 1:
        steps.append(f"Divide both sides by {format_math(a)}: {var} = {format_math(result.answer[0])}")
    else:
        steps.append(f"Solution: {var} = {format_math(result.answer[0])}")
    return StepExplanation(method="Linear Equation Isolation", steps=steps)


def _quadratic_steps(problem: ParsedProblem, result: SolveResult) -> StepExplanation:
    """Generate steps for a 1-variable quadratic equation (factoring or formula)."""
    var = result.extra["variable"]
    diff_expr = simplify(problem.lhs - problem.rhs)
    poly = Poly(diff_expr, var)
    a, b, c = poly.all_coeffs()
    factored = result.extra["factored"]

    steps = [
        f"Start with the equation: {format_math(problem.lhs)} = {format_math(problem.rhs)}",
        f"Write in standard form (a{var}² + b{var} + c = 0): {format_math(diff_expr)} = 0  (a={format_math(a)}, b={format_math(b)}, c={format_math(c)})",
    ]

    # Check whether factoring produced genuine linear factors (not an unfactored quadratic).
    is_factored = (
        isinstance(factored, Mul)
        and any(arg.has(var) for arg in factored.args)
        and all(not arg.has(var) or Poly(arg, var).degree() <= 1 for arg in factored.args)
    ) or (
        isinstance(factored, Pow)
        and factored.base.has(var)
        and Poly(factored.base, var).degree() == 1
    )

    if is_factored:
        steps.append(f"Factor the quadratic expression: {format_math(factored)} = 0")
        steps.append("Set each factor equal to 0 and solve for " + str(var))
        method = "Quadratic Factoring"
    else:
        discriminant = simplify(b**2 - 4 * a * c)
        steps.append(f"Apply the quadratic formula: {var} = (-b ± √(b² - 4ac)) / (2a)")
        steps.append(f"Compute the discriminant: b² - 4ac = {format_math(discriminant)}")
        method = "Quadratic Formula"

    roots_text = ", ".join(format_math(r) for r in result.answer)
    steps.append(f"Roots: {var} = {roots_text}")
    return StepExplanation(method=method, steps=steps)


def _equation_steps(problem: ParsedProblem, result: SolveResult) -> StepExplanation:
    """Dispatch equation step generation by polynomial degree."""
    status = result.extra.get("status")
    if status == "identity":
        return StepExplanation(
            method="Algebraic Identity Verification",
            steps=[
                f"Start with the equation: {format_math(problem.lhs)} = {format_math(problem.rhs)}",
                f"Subtract both sides: ({format_math(problem.lhs)}) - ({format_math(problem.rhs)}) = 0",
                f"Both sides are identically equal for every value of {result.extra['variable']}.",
            ],
        )
    if status == "contradiction":
        return StepExplanation(
            method="Inconsistent Equation Analysis",
            steps=[
                f"Start with the equation: {format_math(problem.lhs)} = {format_math(problem.rhs)}",
                f"Subtract both sides: {format_math(simplify(problem.lhs - problem.rhs))} = 0",
                "Non-zero constant cannot equal 0 — no solution exists.",
            ],
        )

    if len(problem.variables) != 1:
        return StepExplanation(
            method="Direct Symbolic Solve",
            steps=[
                f"Start with the equation: {format_math(problem.lhs)} = {format_math(problem.rhs)}",
                "Step-by-step breakdown is not yet implemented for multi-variable equations.",
            ],
        )

    var = problem.variables[0]
    diff_expr = simplify(problem.lhs - problem.rhs)
    try:
        deg = Poly(diff_expr, var).degree()
    except Exception:
        deg = -1

    if deg == 1:
        return _linear_steps(problem, result)
    if deg == 2:
        return _quadratic_steps(problem, result)

    return StepExplanation(
        method="Direct Symbolic Solve",
        steps=[
            f"Start with the equation: {format_math(problem.lhs)} = {format_math(problem.rhs)}",
            "Solved symbolically using SymPy (detailed steps for this equation type are not yet implemented).",
        ],
    )


def _expression_steps(
    problem: ParsedProblem,
    classification: ProblemClassification,
    result: SolveResult,
) -> StepExplanation:
    """Generate steps for numeric or algebraic expressions (including squares)."""
    steps = [f"Original expression: {problem.raw_input.strip()}"]
    expanded = result.extra["expanded"]

    if classification.has_square and problem.variables:
        steps.append(
            "Recognized a squared/polynomial expression — expand powers and combine like terms."
        )
        if expanded != problem.lhs:
            steps.append(f"Expanded form: {format_math(expanded)}")
        method = "Square Expansion & Simplification"
    elif classification.has_square:
        steps.append("Evaluate the squared terms first, then combine remaining arithmetic.")
        method = "Power & Arithmetic Evaluation"
    else:
        steps.append("Simplify the expression by combining terms.")
        method = "Expression Simplification"

    steps.append(f"Final simplified value: {format_math(result.answer)}")
    return StepExplanation(method=method, steps=steps)


def _system_steps(
    problem: ParsedProblem,
    classification: ProblemClassification,
    result: SolveResult,
) -> StepExplanation:
    """Generate steps for a system of simultaneous equations."""
    steps = [
        f"Equation {idx}: {format_math(lhs)} = {format_math(rhs)}"
        for idx, (lhs, rhs) in enumerate(problem.equations, start=1)
    ]
    vars_text = ", ".join(str(v) for v in problem.variables)
    steps.append(f"Identify variables to solve for: {vars_text}")

    if classification.label == "Linear System of Equations":
        method = "Simultaneous Linear System (Elimination / Substitution)"
        steps.append("Solve the linear equations simultaneously using substitution or elimination.")
    else:
        method = "Simultaneous Nonlinear System (Substitution)"
        steps.append(
            "Use substitution between equations to reduce to a single-variable equation, then solve."
        )

    if not result.answer:
        steps.append("No solution satisfies all equations simultaneously.")
    else:
        for idx, sol in enumerate(result.answer, start=1):
            pair = ", ".join(f"{var} = {format_math(val)}" for var, val in sol.items())
            steps.append(f"Solution {idx}: {pair}")
    return StepExplanation(method=method, steps=steps)


def _split_product(expr: Mul, var) -> tuple:
    """Split a Mul expression into (u, v) where both depend on var."""
    dep_factors = [arg for arg in expr.args if arg.has(var)]
    const_factors = [arg for arg in expr.args if not arg.has(var)]
    u = Mul(*const_factors, dep_factors[0])
    v = Mul(*dep_factors[1:])
    return u, v


def _derivative_steps(problem: ParsedProblem, result: SolveResult) -> StepExplanation:
    """Generate rule-aware steps for differentiation (Power, Product, Quotient, Chain, Trig)."""
    expr = problem.lhs
    var = result.extra["variable"]
    answer = result.answer
    order = result.extra.get("order", 1)
    if order > 1:
        steps = [f"Compute {order}-order derivative d^{order}/d{var}^{order}[{format_math(expr)}]"]
        current = expr
        for step_idx in range(1, order + 1):
            current = simplify(safe_real_diff(current, var))
            steps.append(f"Step {step_idx} (d/d{var}): {format_math(current)}")
        return StepExplanation(method=f"Sequential {order}-Order Differentiation", steps=steps)

    steps = [f"Differentiate {format_math(expr)} with respect to {var}: d/d{var}[{format_math(expr)}]"]

    if not expr.has(var):
        steps.append(f"{format_math(expr)} is constant with respect to {var}, so its derivative is 0.")
        return StepExplanation(method="Constant Derivative Rule", steps=steps)

    numer, denom = expr.as_numer_denom()
    if denom != 1 and denom.has(var):
        du = diff(numer, var)
        dv = diff(denom, var)
        steps.append(f"Identify Quotient Rule: u = {format_math(numer)}, v = {format_math(denom)}")
        steps.append(f"Compute derivatives: u' = {format_math(du)}, v' = {format_math(dv)}")
        steps.append("Apply d/d" + str(var) + "[u / v] = (u'·v - u·v') / v²")
        steps.append(f"Simplify: {format_math(answer)}")
        return StepExplanation(method="Quotient Rule", steps=steps)

    if isinstance(expr, Mul) and sum(1 for a in expr.args if a.has(var)) >= 2:
        u, v = _split_product(expr, var)
        du = diff(u, var)
        dv = diff(v, var)
        steps.append(f"Identify Product Rule: u = {format_math(u)}, v = {format_math(v)}")
        steps.append(f"Compute derivatives: u' = {format_math(du)}, v' = {format_math(dv)}")
        steps.append(
            f"Apply u'·v + u·v' = ({format_math(du)})·({format_math(v)}) + ({format_math(u)})·({format_math(dv)})"
        )
        steps.append(f"Simplify: {format_math(answer)}")
        return StepExplanation(method="Product Rule", steps=steps)

    if isinstance(expr, Add):
        steps.append("Apply Sum/Difference Rule: differentiate each term separately.")
        for term in expr.args:
            steps.append(f"  d/d{var}[{format_math(term)}] = {format_math(diff(term, var))}")
        steps.append(f"Combine results: {format_math(answer)}")
        return StepExplanation(method="Sum & Power / Term-by-Term Rule", steps=steps)

    if isinstance(expr, (sin, cos, tan, exp, log, Function)) and expr.args:
        inner = expr.args[0]
        if inner == var:
            steps.append(f"Apply standard derivative identity for {expr.func.__name__}({var}).")
            steps.append(f"Result: {format_math(answer)}")
            method = "Trigonometric Derivative" if expr.func in (sin, cos, tan) else "Standard Function Derivative"
            return StepExplanation(method=method, steps=steps)
        du = diff(inner, var)
        steps.append(f"Apply Chain Rule: let inner u = {format_math(inner)}")
        steps.append(f"Outer derivative × inner derivative (du/d{var} = {format_math(du)})")
        steps.append(f"Simplify: {format_math(answer)}")
        return StepExplanation(method="Chain Rule", steps=steps)

    if isinstance(expr, Pow) and expr.base.has(var) and expr.exp.has(var):
        steps.append("Apply Logarithmic Differentiation: take ln of both sides since both base and exponent depend on " + str(var))
        steps.append(f"Result: {format_math(answer)}")
        return StepExplanation(method="Logarithmic Differentiation", steps=steps)

    if isinstance(expr, Pow) and not expr.base.has(var) and expr.exp.has(var):
        steps.append(f"Apply Exponential Derivative Rule: d/d{var}(a^u) = a^u · ln(a) · u'")
        steps.append(f"Result: {format_math(answer)}")
        return StepExplanation(method="Exponential Derivative Rule", steps=steps)

    if isinstance(expr, Pow) and expr.base != var and expr.base.has(var):
        inner = expr.base
        du = diff(inner, var)
        steps.append(f"Apply Chain Rule + Power Rule: let u = {format_math(inner)}")
        steps.append(f"Differentiate outer power and multiply by du/d{var} = {format_math(du)}")
        steps.append(f"Simplify: {format_math(answer)}")
        return StepExplanation(method="Chain Rule + Power Rule", steps=steps)

    steps.append(f"Apply Power Rule: d/d{var}({var}ⁿ) = n·{var}^(n - 1)")
    steps.append(f"Result: {format_math(answer)}")
    return StepExplanation(method="Power Rule", steps=steps)


def _partial_derivative_steps(problem: ParsedProblem, result: SolveResult) -> StepExplanation:
    """Generate steps for single, all-variable, or mixed partial differentiation."""
    expr = problem.lhs
    mode = result.extra["mode"]

    if mode == "mixed":
        wrt_vars = result.extra["wrt_vars"]
        order_str = ", ".join(str(v) for v in wrt_vars)
        steps = [f"Compute higher-order / mixed partial derivative of {format_math(expr)} wrt ({order_str})"]
        current = expr
        for idx, var in enumerate(wrt_vars, start=1):
            others = [str(v) for v in problem.variables if v != var]
            const_note = f" (treat {', '.join(others)} as constant)" if others else ""
            current = simplify(safe_real_diff(current, var))
            steps.append(f"Step {idx}: ∂/∂{var}{const_note} → {format_math(current)}")
        return StepExplanation(method="Sequential Partial Differentiation", steps=steps)

    if mode == "all":
        steps = [f"Function: f = {format_math(expr)}"]
        for var, partial_ans in result.answer.items():
            others = [str(v) for v in problem.variables if v != var]
            steps.append(
                f"Hold {', '.join(others)} constant and differentiate wrt {var}: ∂f/∂{var} = {format_math(partial_ans)}"
            )
        return StepExplanation(method="First-Order Partial Derivatives (Gradient)", steps=steps)

    var = result.extra["variable"]
    constants = result.extra["constants"]
    base_explanation = _derivative_steps(problem, result)
    steps = list(base_explanation.steps)
    if constants:
        const_list = ", ".join(str(c) for c in constants)
        steps[0] = f"Partial derivative ∂/∂{var}[{format_math(expr)}] — treat {const_list} as constant."
    else:
        steps[0] = f"Partial derivative ∂/∂{var}[{format_math(expr)}]."
    return StepExplanation(
        method=f"Partial Differentiation ({base_explanation.method})",
        steps=steps,
    )


def _detect_u_sub(expr, var):
    """Detect simple u-substitution patterns like 2x*cos(x^2), x*(x^2+1)^n, or sin(3x)."""
    if isinstance(expr, (sin, cos, exp)) and expr.args and expr.args[0] != var and expr.args[0].has(var):
        inner = expr.args[0]
        du = diff(inner, var)
        if not du.has(var):
            return inner, du
    if isinstance(expr, Pow) and expr.base != var and expr.base.has(var):
        du = diff(expr.base, var)
        if not du.has(var):
            return expr.base, du
    if isinstance(expr, Mul):
        for arg in expr.args:
            inner = None
            if isinstance(arg, (sin, cos, exp)) and arg.args and arg.args[0] != var:
                inner = arg.args[0]
            elif isinstance(arg, Pow) and arg.base != var and arg.base.has(var):
                inner = arg.base
            if inner is not None:
                du = diff(inner, var)
                rest = simplify(expr / arg)
                ratio = simplify(rest / du) if du != 0 else None
                if ratio is not None and not ratio.has(var):
                    return inner, du
    return None


def _pick_ibp_parts(expr, var):
    """Select (u, dv) using LIATE priority for Integration by Parts."""
    if expr.func in (log,) or expr.func.__name__ in {"atan", "asin", "acos"}:
        return expr, 1
    if not isinstance(expr, Mul):
        return None
    dep = [arg for arg in expr.args if arg.has(var)]
    const = [arg for arg in expr.args if not arg.has(var)]
    if len(dep) < 2:
        return None

    def _liate_rank(term) -> int:
        if term.has(log):
            return 0
        if any(term.has(fn) for fn in ("atan", "asin", "acos")):
            return 1
        if term.is_polynomial(var):
            return 2
        if term.has(sin, cos, tan):
            return 3
        if term.has(exp):
            return 4
        return 5

    ranked = sorted(dep, key=_liate_rank)
    u = ranked[0]
    dv = Mul(*const, *ranked[1:])
    # Only treat as IBP when u isn't purely algebraic alongside algebraic (that would simplify).
    if _liate_rank(u) == 2 and all(_liate_rank(other) == 2 for other in ranked[1:]):
        return None
    return u, dv


SPECIAL_INTEGRAL_FUNCTIONS = {
    "erf": "Error Function erf",
    "erfc": "Complementary Error Function erfc",
    "erfi": "Imaginary Error Function erfi",
    "Si": "Sine Integral Si",
    "Ci": "Cosine Integral Ci",
    "Shi": "Hyperbolic Sine Integral Shi",
    "Chi": "Hyperbolic Cosine Integral Chi",
    "Ei": "Exponential Integral Ei",
    "li": "Logarithmic Integral li",
    "fresnels": "Fresnel Sine Integral S",
    "fresnelc": "Fresnel Cosine Integral C",
    "gamma": "Gamma Function",
    "lowergamma": "Lower Incomplete Gamma Function",
    "uppergamma": "Upper Incomplete Gamma Function",
    "polylog": "Polylogarithm Li",
    "hyper": "Hypergeometric Function ₂F₁",
    "meijerg": "Meijer G-Function",
}


def _find_special_functions(expr) -> list[str]:
    """Return readable names for any non-elementary special functions in an antiderivative."""
    found: list[str] = []
    for atom in expr.atoms(Function):
        name = atom.func.__name__
        if name in SPECIAL_INTEGRAL_FUNCTIONS and SPECIAL_INTEGRAL_FUNCTIONS[name] not in found:
            found.append(SPECIAL_INTEGRAL_FUNCTIONS[name])
    return found


def _indefinite_steps(expr, var, antideriv, has_closed_form: bool) -> StepExplanation:
    """Build step-by-step explanation for an indefinite integral."""
    steps = [f"Set up indefinite integral: ∫ ({format_math(expr)}) d{var}"]
    if not has_closed_form or antideriv is None:
        steps.append("No elementary closed-form antiderivative exists for this integrand.")
        return StepExplanation(method="Non-Elementary Integral", steps=steps)

    special_funcs = _find_special_functions(antideriv)
    if special_funcs:
        steps.append(
            "This integrand has no elementary closed-form antiderivative; "
            f"it is expressed using: {', '.join(special_funcs)}."
        )
        steps.append(f"Result: {format_math(antideriv)} + C")
        return StepExplanation(
            method="Special Function Integral (Non-Elementary)",
            steps=steps,
        )

    if not expr.has(var):
        steps.append(f"Integrate constant {format_math(expr)} wrt {var}: {format_math(antideriv)} + C")
        return StepExplanation(method="Constant Integration Rule", steps=steps)

    exp_cancel = match_exp_cancellation(expr, var)
    if exp_cancel is not None:
        exp_part, f_cand, result_expr = exp_cancel
        steps.append(
            f"Recognize textbook pattern ∫ e^(kx)·(k·f({var}) + f'({var})) d{var} = e^(kx)·f({var}) + C"
        )
        steps.append(f"Here e^(kx) = {format_math(exp_part)} and f({var}) = {format_math(f_cand)}")
        steps.append(f"Result: {format_math(result_expr)} + C")
        return StepExplanation(method="Exponential Cancellation Rule", steps=steps)

    if isinstance(expr, Add):
        steps.append("Apply Sum/Difference Rule: integrate each term separately.")
        for term in expr.args:
            steps.append(f"  ∫ ({format_math(term)}) d{var} = {format_math(integrate(term, var))}")
        steps.append(f"Combine and add constant of integration: {format_math(antideriv)} + C")
        return StepExplanation(method="Sum & Power / Term-by-Term Integration", steps=steps)

    u_sub = _detect_u_sub(expr, var)
    if u_sub is not None:
        inner, du = u_sub
        steps.append(f"Apply u-Substitution: let u = {format_math(inner)}  ⇒  du = ({format_math(du)}) d{var}")
        steps.append(f"Integrate in terms of u and substitute back u = {format_math(inner)}")
        steps.append(f"Result: {format_math(antideriv)} + C")
        return StepExplanation(method="u-Substitution", steps=steps)

    ibp = _pick_ibp_parts(expr, var)
    if ibp is not None:
        u, dv = ibp
        du = diff(u, var)
        v = integrate(dv, var)
        steps.append(f"Apply Integration by Parts (LIATE): let u = {format_math(u)}, dv = {format_math(dv)} d{var}")
        steps.append(f"Compute du = ({format_math(du)}) d{var} and v = {format_math(v)}")
        steps.append("Use ∫ u dv = u·v - ∫ v du")
        steps.append(f"Result: {format_math(antideriv)} + C")
        return StepExplanation(method="Integration by Parts", steps=steps)

    if expr.has(sin, cos, tan, sec, csc, cot):
        steps.append(f"Apply standard trigonometric integration identity wrt {var}.")
        steps.append(f"Result: {format_math(antideriv)} + C")
        return StepExplanation(method="Trigonometric Integration", steps=steps)

    steps.append(f"Apply Power / Standard Integration Rule wrt {var}.")
    steps.append(f"Result: {format_math(antideriv)} + C")
    return StepExplanation(method="Power & Standard Integration Rule", steps=steps)


def _integral_steps(problem: ParsedProblem, result: SolveResult) -> StepExplanation:
    """Generate steps for indefinite or definite integration."""
    var = result.extra["variable"]
    limits = result.extra["limits"]
    antideriv = result.extra["antiderivative"]

    if limits is None:
        return _indefinite_steps(
            problem.lhs,
            var,
            antideriv,
            result.extra["has_closed_form"],
        )

    lower, upper = limits
    steps = [f"Set up definite integral from {format_math(lower)} to {format_math(upper)}: ∫[{format_math(lower)}..{format_math(upper)}] ({format_math(problem.lhs)}) d{var}"]
    if str(result.answer) in {"nan", "zoo"} or result.answer in (oo, -oo) or result.answer.has(AccumBounds):
        steps.append("Integral is divergent or undefined across a singularity or unbounded region.")
        return StepExplanation(method="Divergent / Undefined Definite Integral", steps=steps)

    if antideriv is not None:
        indef = _indefinite_steps(problem.lhs, var, antideriv, True)
        steps.append(f"Find antiderivative F({var}) using {indef.method}: F({var}) = {format_math(antideriv)}")
        steps.append(f"Apply Fundamental Theorem of Calculus: F({format_math(upper)}) - F({format_math(lower)})")
        method = f"Definite Integration ({indef.method})"
    elif result.extra["is_numerical"]:
        steps.append("No elementary antiderivative found; evaluated numerically via quadrature.")
        method = "Numerical Definite Integration"
    else:
        steps.append("Evaluated definite integral symbolically across the given bounds.")
        method = "Definite Integration"

    steps.append(f"Result: {format_math(result.answer)}")
    return StepExplanation(method=method, steps=steps)


def _multi_integral_steps(problem: ParsedProblem, result: SolveResult) -> StepExplanation:
    """Generate iterated inner-to-outer steps for 2D, 3D, and N-fold integration."""
    axes = result.extra["axes"]
    limits_list = result.extra["limits_list"]
    stages = result.extra["stages"]
    order = len(axes)
    order_names = {2: "Double", 3: "Triple", 4: "Quadruple"}
    kind = order_names.get(order, f"{order}-Fold")
    diffs_str = " ".join(f"d{v}" for v in axes)

    if limits_list is None:
        sym = "∬" if order == 2 else ("∭" if order == 3 else f"∫^{order}")
        steps = [f"Set up indefinite {kind.lower()} integral: {sym} ({format_math(problem.lhs)}) {diffs_str}"]
        if not result.extra["has_closed_form"]:
            steps.append(f"No elementary closed-form {kind.lower()} antiderivative found.")
            return StepExplanation(method=f"Non-Elementary {kind} Integral", steps=steps)

        prev_expr = problem.lhs
        for idx, stage in enumerate(stages, start=1):
            var = stage["var"]
            others = [str(v) for v in axes if v != var]
            note = f", treating {', '.join(others)} as constant" if idx < order else ""
            label = "Inner" if idx == 1 else ("Outer" if idx == order else f"Stage {idx}")
            steps.append(
                f"Step {idx} ({label} integral wrt {var}{note}): "
                f"∫ ({format_math(prev_expr)}) d{var} = {format_math(stage['result'])}"
            )
            prev_expr = stage["result"]
        return StepExplanation(method=f"Iterated Indefinite {kind} Integration", steps=steps)

    bounds_prefix = " ".join(
        f"∫[{format_math(lo)}..{format_math(hi)}]"
        for lo, hi in reversed(limits_list)
    )
    steps = [
        f"Set up iterated definite {kind.lower()} integral: "
        f"{bounds_prefix} ({format_math(problem.lhs)}) {diffs_str}"
    ]
    for idx, stage in enumerate(stages, start=1):
        var = stage["var"]
        lo, hi = stage["limits"]
        label = "Inner" if idx == 1 else ("Outer" if idx == order else f"Stage {idx}")
        if (idx == order and result.extra["is_numerical"]) or stage["result"].has(Integral):
            steps.append(f"Step {idx} ({label} integral): evaluated numerically across remaining bounds.")
            return StepExplanation(method=f"Numerical Definite {kind} Integration", steps=steps)
        steps.append(
            f"Step {idx} ({label} integral wrt {var} from {format_math(lo)} to {format_math(hi)}): "
            f"{format_math(stage['result'])}"
        )
    return StepExplanation(method=f"Iterated Definite {kind} Integration", steps=steps)


def _matrix_steps(problem: ParsedProblem, result: SolveResult) -> StepExplanation:
    """Generate clear linear-algebra steps for matrix operations."""
    op = result.extra["op"]
    mat = result.extra["matrix"]
    dims = f"{mat.rows}×{mat.cols}"
    steps = [f"Input matrix ({dims}): {format_math(mat)}"]

    if op == "det":
        if mat.rows == 2:
            a, b, c, d = mat[0, 0], mat[0, 1], mat[1, 0], mat[1, 1]
            steps.append(
                f"Apply 2×2 determinant formula (a·d - b·c): "
                f"({format_math(a)})·({format_math(d)}) - ({format_math(b)})·({format_math(c)})"
            )
        elif mat.rows == 3:
            steps.append("Expand determinant by cofactors along the first row.")
        else:
            steps.append(f"Compute {dims} determinant via row reduction / cofactor expansion.")
        steps.append(f"Determinant = {format_math(result.answer)}")
        return StepExplanation(method="Matrix Determinant", steps=steps)

    if op == "inv":
        det_val = result.extra["det"]
        steps.append(f"Verify invertibility: det(A) = {format_math(det_val)} ≠ 0.")
        if mat.rows == 2:
            steps.append("Apply 2×2 inverse formula: (1 / det) · [d, -b; -c, a].")
        else:
            steps.append("Augment [A | I] and row-reduce to [I | A⁻¹].")
        steps.append(f"A⁻¹ = {format_math(result.answer)}")
        return StepExplanation(method="Matrix Inversion", steps=steps)

    if op == "transpose":
        steps.append("Swap rows and columns: (Aᵀ)[i, j] = A[j, i].")
        steps.append(f"Aᵀ = {format_math(result.answer)}")
        return StepExplanation(method="Matrix Transpose", steps=steps)

    if op == "rref":
        pivots = result.extra["pivots"]
        steps.append("Apply Gaussian-Jordan elimination to reach Reduced Row Echelon Form.")
        steps.append(f"Identified {len(pivots)} pivot column(s): {list(pivots)}")
        return StepExplanation(method="Gauss-Jordan Elimination (RREF)", steps=steps)

    if op == "rank":
        pivots = result.extra["pivots"]
        steps.append(f"Row-reduce to RREF: {format_math(result.extra['rref'])}")
        steps.append(f"Count non-zero pivot rows: rank = {result.answer} (pivots at {list(pivots)})")
        return StepExplanation(method="Rank via RREF Pivots", steps=steps)

    if op == "trace":
        diag = " + ".join(format_math(mat[i, i]) for i in range(mat.rows))
        steps.append(f"Sum main diagonal entries: {diag}")
        steps.append(f"Trace = {format_math(result.answer)}")
        return StepExplanation(method="Diagonal Trace Sum", steps=steps)

    if op == "eigenvalues":
        steps.append(f"Form characteristic polynomial det(A - λI) = {format_math(result.extra['charpoly'])} = 0")
        eigs = ", ".join(f"{format_math(val)} (mult {mult})" for val, mult in result.answer.items())
        steps.append(f"Solve for λ: {eigs}")
        return StepExplanation(method="Characteristic Polynomial Eigenvalues", steps=steps)

    if op == "eigenvectors":
        steps.append("Solve (A - λI)v = 0 for each eigenvalue λ.")
        for eig_val, mult, vecs in result.answer:
            vec_text = ", ".join(format_math(v) for v in vecs)
            steps.append(f"λ = {format_math(eig_val)} (mult {mult}) → basis vector(s): {vec_text}")
        return StepExplanation(method="Eigenspace Basis Computation", steps=steps)

    if op == "solve_linear":
        rhs = result.extra["rhs"]
        unknowns = result.extra["unknowns"]
        steps[0] = f"Solve linear system A·x = b with A = {format_math(mat)} and b = {format_math(rhs)}"
        steps.append(f"Solve for unknowns ({', '.join(str(u) for u in unknowns)}) using Gaussian elimination.")
        if result.answer is None:
            steps.append("System is inconsistent — no solution exists.")
        else:
            steps.append(f"Solution vector: {format_math(result.answer)}")
        return StepExplanation(method="Linear Matrix System Solve (Ax = b)", steps=steps)

    if op == "arithmetic":
        steps[0] = f"Evaluate matrix arithmetic expression: {problem.raw_input.strip()}"
        steps.append(f"Result ({result.answer.rows}×{result.answer.cols}): {format_math(result.answer)}")
        return StepExplanation(method="Matrix Arithmetic Evaluation", steps=steps)

    summary = result.extra["summary"]
    steps.append(f"Shape: {summary['shape'][0]}×{summary['shape'][1]}, Rank: {summary['rank']}")
    if "det" in summary:
        steps.append(f"Determinant: {format_math(summary['det'])}, Trace: {format_math(summary['trace'])}")
    return StepExplanation(method="Matrix Property Inspection", steps=steps)


def _graph_steps(result: SolveResult) -> StepExplanation:
    """Generate readable summary steps for a 2D function graph."""
    x_min, x_max = result.extra["x_range"]
    var = result.extra["variable"]
    curves = result.extra["curves"]
    n_pts = curves[0]["points"] if curves else result.extra["total_points"]
    steps = [
        f"Sample {len(curves)} curve(s) across {var} ∈ [{x_min:g}, {x_max:g}] ({n_pts} points).",
    ]
    for idx, curve in enumerate(curves, start=1):
        details = [f"y ∈ [{curve['min_y']}, {curve['max_y']}]"]
        if curve["y_intercept"] is not None:
            details.append(f"y-intercept = {curve['y_intercept']}")
        steps.append(f"Curve {idx}: y = {curve['label']}  ({', '.join(details)})")
    steps.append(f"Saved PNG plot: {result.answer}")
    return StepExplanation(method="2D Function Sampling & Plot (Matplotlib)", steps=steps)


def _graph3d_steps(result: SolveResult) -> StepExplanation:
    """Generate readable summary steps for a 3D surface plot."""
    x_min, x_max = result.extra["x_range"]
    y_min, y_max = result.extra["y_range"]
    var_x, var_y = result.extra["variables"]
    surfaces = result.extra["surfaces"]
    steps = [
        f"Sample {len(surfaces)} surface(s) on {var_x} ∈ [{x_min:g}, {x_max:g}] × {var_y} ∈ [{y_min:g}, {y_max:g}] (90×90 grid).",
    ]
    for idx, surf in enumerate(surfaces, start=1):
        steps.append(
            f"Surface {idx}: z = {surf['label']}  (z ∈ [{surf['min_z']}, {surf['max_z']}], {surf['points']} points)"
        )
    steps.append(f"Saved 3D PNG plot: {result.answer}")
    return StepExplanation(method="3D Surface Mesh & Contour Plot (Matplotlib)", steps=steps)


def _limit_steps(problem: ParsedProblem, result: SolveResult) -> StepExplanation:
    """Generate step-by-step explanation for symbolic limit evaluation."""
    var = result.extra["variable"]
    point = result.extra["point"]
    direction = result.extra["direction"]
    dir_badge = direction if direction in {"+", "-"} else ""
    steps = [f"Evaluate limit: lim[{var} → {format_math(point)}{dir_badge}] ({format_math(problem.lhs)})"]

    method = "Limit Evaluation"
    try:
        sub_val = problem.lhs.subs(var, point)
        if not sub_val.has(oo) and str(sub_val) not in {"nan", "zoo"} and result.extra["exists"]:
            if simplify(sub_val - result.answer) == 0:
                steps.append(f"Direct substitution at {var} = {format_math(point)} gives {format_math(sub_val)}")
                return StepExplanation(method="Direct Substitution Limit", steps=steps)
    except Exception:
        pass

    if direction == "+-" and result.extra.get("left") is not None:
        steps.append(f"Left-hand limit ({var} → {format_math(point)}⁻): {format_math(result.extra['left'])}")
        steps.append(f"Right-hand limit ({var} → {format_math(point)}⁺): {format_math(result.extra['right'])}")
        if not result.extra["exists"]:
            steps.append("Left and right limits differ or oscillate — two-sided limit does not exist.")
            return StepExplanation(method="One-Sided Limit Comparison", steps=steps)
        method = "Algebraic / L'Hôpital Limit Evaluation"
    elif not result.extra["exists"]:
        steps.append("Expression oscillates without converging — limit does not exist.")
        return StepExplanation(method="Limit Non-Existence Analysis", steps=steps)

    steps.append(f"Result: {format_math(result.answer)}")
    return StepExplanation(method=method, steps=steps)


def _taylor_steps(problem: ParsedProblem, result: SolveResult) -> StepExplanation:
    """Generate step-by-step Taylor/Maclaurin derivative coefficients."""
    var = result.extra["variable"]
    x0 = result.extra["center"]
    order_n = result.extra["order"]
    name = "Maclaurin" if x0 == 0 else "Taylor"
    term_base = str(var) if x0 == 0 else f"({var} - {format_math(x0)})"
    steps = [
        f"Expand {format_math(problem.lhs)} around {var} = {format_math(x0)} up to O({term_base}^{order_n}) using Σ f^(k)({format_math(x0)})/k! · {term_base}^k"
    ]
    deriv = problem.lhs
    non_zero_count = 0
    for k in range(order_n):
        if k > 0:
            deriv = diff(deriv, var)
        val = simplify(deriv.subs(var, x0))
        if val != 0 and non_zero_count < 4:
            non_zero_count += 1
            steps.append(f"Order k={k}: f^({k})({format_math(x0)}) = {format_math(val)}")
    steps.append(f"Polynomial: {format_math(result.answer)}")
    return StepExplanation(method=f"{name} Series Expansion", steps=steps)


def _ode_steps(problem: ParsedProblem, result: SolveResult) -> StepExplanation:
    """Generate readable steps for 1st/higher-order ordinary differential equations."""
    eq = result.extra["eq"]
    hints = result.extra["hints"]
    hint_label = hints[0].replace("_", " ").title() if hints else "Symbolic ODE Solve"
    steps = [
        f"Differential equation (order {result.extra['order']}): {format_math(eq.lhs)} = {format_math(eq.rhs)}",
        f"Recognized ODE type: {hint_label}",
    ]
    if result.extra["ics"]:
        func_name = str(result.extra["func"].func)
        formatted_ics = []
        for k, v in result.extra["ics"].items():
            if hasattr(k, "expr") and hasattr(k, "point"):
                d_ord = getattr(k.expr, "derivative_count", 0)
                pt = format_math(k.point[0])
                primes = "'" * d_ord
                formatted_ics.append(f"{func_name}{primes}({pt}) = {format_math(v)}")
            else:
                formatted_ics.append(f"{format_math(k)} = {format_math(v)}")
        steps.append(f"Apply initial condition(s): {', '.join(formatted_ics)}")
    sol = result.answer
    steps.append(f"Solution: {format_math(sol.lhs)} = {format_math(sol.rhs)}")
    return StepExplanation(method=f"ODE Solver ({hint_label})", steps=steps)


def generate_steps(
    problem: ParsedProblem,
    classification: ProblemClassification,
    result: SolveResult,
) -> StepExplanation:
    """Build step-by-step explanations for a solved problem without inventing unsupported steps."""
    if result.category == "ode":
        return _ode_steps(problem, result)

    if result.category == "limit":
        return _limit_steps(problem, result)

    if result.category == "taylor":
        return _taylor_steps(problem, result)

    if result.category == "graph3d":
        return _graph3d_steps(result)

    if result.category == "graph":
        return _graph_steps(result)

    if result.category == "matrix":
        return _matrix_steps(problem, result)

    if result.category in {"double_integral", "multi_integral"}:
        return _multi_integral_steps(problem, result)

    if result.category == "integral":
        return _integral_steps(problem, result)

    if result.category == "partial_derivative":
        return _partial_derivative_steps(problem, result)

    if result.category == "derivative":
        return _derivative_steps(problem, result)

    if result.category == "system":
        return _system_steps(problem, classification, result)

    if result.category == "equation":
        return _equation_steps(problem, result)

    if result.category == "equality_check":
        lhs_val = result.extra["lhs_simplified"]
        rhs_val = result.extra["rhs_simplified"]
        steps = [
            f"Left side simplifies to: {lhs_val}",
            f"Right side simplifies to: {rhs_val}",
            f"Compare both sides: {lhs_val} == {rhs_val} is {result.answer}",
        ]
        return StepExplanation(method="Equality Verification", steps=steps)

    return _expression_steps(problem, classification, result)
