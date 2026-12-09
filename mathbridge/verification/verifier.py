"""Verify solved answers independently using SymPy substitution and finite differences."""

from sympy import diff, simplify

from mathbridge.parser.expression_parser import ParsedProblem
from mathbridge.solver.basic_solver import SolveResult


def _verify_derivative_numerically(expr, derivative, var) -> bool:
    """Check derivative numerically via central finite difference at safe points."""
    h = 1e-6
    for point in (1.37, 0.73, 2.11, 3.41, -0.63):
        try:
            f_plus = complex(expr.subs(var, point + h).evalf())
            f_minus = complex(expr.subs(var, point - h).evalf())
            approx_slope = (f_plus - f_minus) / (2 * h)
            expected = complex(derivative.subs(var, point).evalf())
            tolerance = max(1e-4, 1e-4 * abs(expected))
            if abs(approx_slope - expected) <= tolerance:
                return True
        except Exception:
            continue
    return False


def verify_solution(problem: ParsedProblem, result: SolveResult) -> bool:
    """Check whether the calculated answer satisfies the original problem."""
    if result.category == "derivative":
        var = result.extra["variable"]
        if simplify(diff(problem.lhs, var) - result.answer) != 0:
            return False
        if len(problem.variables) <= 1:
            return _verify_derivative_numerically(problem.lhs, result.answer, var)
        return True

    if result.category == "system":
        if not result.answer:
            return False
        return all(
            simplify((lhs - rhs).subs(sol)) == 0
            for sol in result.answer
            for lhs, rhs in problem.equations
        )

    if result.category == "equation":
        if problem.rhs is None or not result.answer:
            return False
        target = result.extra["variable"]
        difference = problem.lhs - problem.rhs
        return all(
            simplify(difference.subs(target, root)) == 0
            for root in result.answer
        )

    if result.category == "equality_check":
        return True

    return simplify(problem.lhs - result.answer) == 0
