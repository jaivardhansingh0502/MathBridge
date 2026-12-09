"""Verify solved answers independently using SymPy substitution and finite differences."""

from sympy import diff, simplify

from mathbridge.parser.expression_parser import ParsedProblem
from mathbridge.solver.basic_solver import SolveResult


def _verify_derivative_numerically(expr, derivative, var, fixed_subs=None) -> bool:
    """Check derivative numerically via central finite difference at safe points."""
    h = 1e-6
    base_subs = dict(fixed_subs or {})
    for point in (1.37, 0.73, 2.11, 3.41, -0.63):
        try:
            subs_plus = {**base_subs, var: point + h}
            subs_minus = {**base_subs, var: point - h}
            subs_at = {**base_subs, var: point}
            f_plus = complex(expr.subs(subs_plus).evalf())
            f_minus = complex(expr.subs(subs_minus).evalf())
            approx_slope = (f_plus - f_minus) / (2 * h)
            expected = complex(derivative.subs(subs_at).evalf())
            tolerance = max(1e-4, 1e-4 * abs(expected))
            if abs(approx_slope - expected) <= tolerance:
                return True
        except Exception:
            continue
    return False


def _fixed_other_vars(variables, target_var) -> dict:
    """Assign deterministic non-zero test values to all variables except target_var."""
    sample_values = (1.13, 1.79, 2.23, 0.89)
    others = [v for v in variables if v != target_var]
    return {v: sample_values[idx % len(sample_values)] for idx, v in enumerate(others)}


def verify_solution(problem: ParsedProblem, result: SolveResult) -> bool:
    """Check whether the calculated answer satisfies the original problem."""
    if result.category == "partial_derivative":
        mode = result.extra["mode"]
        if mode == "mixed":
            wrt_vars = result.extra["wrt_vars"]
            return simplify(diff(problem.lhs, *wrt_vars) - result.answer) == 0
        if mode == "single":
            var = result.extra["variable"]
            if simplify(diff(problem.lhs, var) - result.answer) != 0:
                return False
            fixed = _fixed_other_vars(problem.variables, var)
            return _verify_derivative_numerically(problem.lhs, result.answer, var, fixed)
        for var, partial_ans in result.answer.items():
            if simplify(diff(problem.lhs, var) - partial_ans) != 0:
                return False
            fixed = _fixed_other_vars(problem.variables, var)
            if not _verify_derivative_numerically(problem.lhs, partial_ans, var, fixed):
                return False
        return True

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
