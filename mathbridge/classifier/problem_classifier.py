"""Classify parsed math input into problem categories."""

from dataclasses import dataclass

from sympy import Poly, degree

from mathbridge.parser.expression_parser import ParsedProblem


@dataclass(frozen=True)
class ProblemClassification:
    """Detected category and metadata for a parsed problem."""

    category: str  # "equation" | "equality_check" | "expression"
    label: str
    has_square: bool


def _detect_square(problem: ParsedProblem) -> bool:
    """Return True if the problem contains a degree-2 polynomial or square power."""
    if problem.has_square:
        return True
    exprs = [problem.lhs] if problem.rhs is None else [problem.lhs - problem.rhs]
    for expr in exprs:
        if problem.variables:
            try:
                poly = Poly(expr, problem.variables[0])
                if degree(poly) == 2:
                    return True
            except Exception:
                pass
    return False


def classify_problem(problem: ParsedProblem) -> ProblemClassification:
    """Determine what kind of math problem the user entered."""
    has_square = _detect_square(problem)

    if problem.has_equals:
        if problem.variables:
            label = "Quadratic Equation" if has_square else "Equation"
            return ProblemClassification(
                category="equation",
                label=label,
                has_square=has_square,
            )
        return ProblemClassification(
            category="equality_check",
            label="Equality Check",
            has_square=has_square,
        )

    label = "Square / Power Expression" if has_square else "Expression"
    return ProblemClassification(
        category="expression",
        label=label,
        has_square=has_square,
    )
