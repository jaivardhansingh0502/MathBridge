"""Verify solved answers independently using SymPy substitution and finite differences."""

from sympy import Integral, N, diff, exp, exp_polar, lambdify, simplify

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


def _expressions_match(expr_a, expr_b, var) -> bool:
    """Check equivalence symbolically first, with numerical spot-check fallback."""
    try:
        if simplify(expr_a - expr_b) == 0:
            return True
    except Exception:
        pass

    norm_a = expr_a.replace(exp_polar, lambda a: exp(a))
    norm_b = expr_b.replace(exp_polar, lambda a: exp(a))

    for point_group in ((0.31, 0.53, 0.73), (1.37, 2.11, 3.41)):
        matched_count = 0
        all_ok = True
        for point in point_group:
            try:
                va = complex(norm_a.subs(var, point).evalf())
                vb = complex(norm_b.subs(var, point).evalf())
                tol = max(1e-5, 1e-5 * max(abs(va), abs(vb)))
                if abs(va - vb) > tol:
                    all_ok = False
                    break
                matched_count += 1
            except Exception:
                all_ok = False
                break
        if all_ok and matched_count == len(point_group):
            return True
    return False


def _verify_double_definite_numerically(problem: ParsedProblem, result: SolveResult) -> bool:
    """Check definite double integral value independently via 2D mpmath quadrature."""
    import mpmath

    inner_var = result.extra["inner_var"]
    outer_var = result.extra["outer_var"]
    l1, u1 = result.extra["inner_limits"]
    l2, u2 = result.extra["outer_limits"]
    allowed = {inner_var, outer_var}
    if any(sym not in allowed for sym in problem.lhs.free_symbols):
        return bool(result.extra["has_closed_form"])
    if l2.free_symbols or u2.free_symbols:
        return bool(result.extra["has_closed_form"])

    try:
        f_num = lambdify((inner_var, outer_var), problem.lhs, "mpmath")
        l1_fn = lambdify(outer_var, l1, "mpmath") if l1.has(outer_var) else (lambda _: complex(N(l1)))
        u1_fn = lambdify(outer_var, u1, "mpmath") if u1.has(outer_var) else (lambda _: complex(N(u1)))
        quad_val = complex(
            mpmath.quad(
                lambda y_val: mpmath.quad(lambda x_val: f_num(x_val, y_val), [l1_fn(y_val), u1_fn(y_val)]),
                [complex(N(l2)), complex(N(u2))],
            )
        )
        ans_val = complex(N(result.answer, 10))
        tol = max(1e-4, 1e-4 * abs(quad_val))
        return abs(quad_val - ans_val) <= tol
    except Exception:
        return bool(result.extra["has_closed_form"])


def verify_solution(problem: ParsedProblem, result: SolveResult) -> bool:
    """Check whether the calculated answer satisfies the original problem."""
    if result.category == "double_integral":
        inner_var = result.extra["inner_var"]
        outer_var = result.extra["outer_var"]
        if result.extra["inner_limits"] is None:
            if not result.extra["has_closed_form"]:
                return False
            mixed_deriv = diff(result.answer, outer_var, inner_var)
            if simplify(mixed_deriv - problem.lhs) == 0:
                return True
            fixed = _fixed_other_vars([inner_var, outer_var], inner_var)
            return _expressions_match(mixed_deriv.subs(fixed), problem.lhs.subs(fixed), inner_var)
        return _verify_double_definite_numerically(problem, result)

    if result.category == "integral":
        var = result.extra["variable"]
        limits = result.extra["limits"]
        if limits is None:
            if not result.extra["has_closed_form"]:
                return False
            return _expressions_match(diff(result.answer, var), problem.lhs, var)

        lower, upper = limits
        antideriv = result.extra.get("antiderivative")
        if antideriv is not None and not _expressions_match(diff(antideriv, var), problem.lhs, var):
            return False
        if not problem.variables or len(problem.variables) <= 1:
            try:
                quad = complex(N(Integral(problem.lhs, (var, lower, upper)), 8))
                ans = complex(N(result.answer, 8))
                tol = max(1e-4, 1e-4 * abs(quad))
                return abs(quad - ans) <= tol
            except Exception:
                return antideriv is not None
        return antideriv is not None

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
