"""Generate student-friendly step-by-step explanations for solved math problems."""

from dataclasses import dataclass

from sympy import Mul, Poly, Pow, simplify

from mathbridge.classifier.problem_classifier import ProblemClassification
from mathbridge.parser.expression_parser import ParsedProblem
from mathbridge.solver.basic_solver import SolveResult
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
        f"Write in standard form (a{var}² + b{var} + c = 0): {format_math(diff_expr)} = 0  (a={a}, b={b}, c={c})",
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


def generate_steps(
    problem: ParsedProblem,
    classification: ProblemClassification,
    result: SolveResult,
) -> StepExplanation:
    """Build step-by-step explanations for a solved problem without inventing unsupported steps."""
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
