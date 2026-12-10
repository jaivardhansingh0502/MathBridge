"""Solve basic expressions, squares, and algebraic equations using SymPy."""

from dataclasses import dataclass
from typing import Any

from sympy import Add, Eq, Integral, Mul, N, Symbol, diff, exp, expand, factor, integrate, simplify, solve

from mathbridge.classifier.problem_classifier import ProblemClassification
from mathbridge.parser.expression_parser import ParsedProblem


@dataclass(frozen=True)
class SolveResult:
    """Output returned by the basic solver."""

    category: str
    label: str
    answer: Any
    extra: dict[str, Any]


def match_exp_cancellation(expr, var):
    """Match textbook integrals of the form e^(k*x) * (k*f(x) + f'(x)) -> e^(k*x) * f(x)."""
    if not isinstance(expr, Mul):
        return None
    exp_factors = [
        arg for arg in expr.args if isinstance(arg, exp) and arg.args and arg.args[0].has(var)
    ]
    if len(exp_factors) != 1:
        return None
    exp_part = exp_factors[0]
    exponent = exp_part.args[0]
    k = simplify(diff(exponent, var))
    if k == 0 or k.has(var):
        return None

    rest = simplify(expr / exp_part)
    expanded_rest = expand(rest)
    for term in Add.make_args(rest) + Add.make_args(expanded_rest):
        f_candidate = simplify(term / k)
        if simplify(k * f_candidate + diff(f_candidate, var) - rest) == 0:
            return exp_part, f_candidate, simplify(exp_part * f_candidate)
    return None


def _resolve_double_vars(problem: ParsedProblem) -> tuple[Symbol, Symbol]:
    """Pick (inner_var, outer_var) for double integration."""
    if len(problem.wrt_vars) >= 2:
        return problem.wrt_vars[0], problem.wrt_vars[1]
    if len(problem.variables) >= 2:
        return problem.variables[0], problem.variables[1]
    if len(problem.variables) == 1:
        first = problem.variables[0]
        second = Symbol("y") if first != Symbol("y") else Symbol("x")
        return first, second
    return Symbol("x"), Symbol("y")


def _order_double_bounds(
    problem: ParsedProblem,
) -> tuple[tuple[Symbol, Any, Any], tuple[Symbol, Any, Any]]:
    """Return ((inner_var, l1, u1), (outer_var, l2, u2)) ordered safely for variable limits."""
    default_inner, default_outer = _resolve_double_vars(problem)
    (v1, l1, u1), (v2, l2, u2) = problem.double_limits  # type: ignore[misc]
    var1 = v1 or default_inner
    var2 = v2 or default_outer
    if var1 == var2:
        raise ValueError("Double integral variables must be distinct.")

    b1_uses_v2 = l1.has(var2) or u1.has(var2)
    b2_uses_v1 = l2.has(var1) or u2.has(var1)
    if b1_uses_v2 and b2_uses_v1:
        raise ValueError("Double integral bounds cannot depend on each other circularly.")
    if b2_uses_v1:
        return (var2, l2, u2), (var1, l1, u1)
    return (var1, l1, u1), (var2, l2, u2)


def _solve_double_integral(
    problem: ParsedProblem,
    classification: ProblemClassification,
) -> SolveResult:
    """Solve an indefinite or definite double integral iteratively."""
    if problem.double_limits is None:
        inner_var, outer_var = _resolve_double_vars(problem)
        inner_res = integrate(problem.lhs, inner_var)
        has_inner = not inner_res.has(Integral)
        inner_clean = simplify(inner_res) if has_inner else inner_res
        outer_res = integrate(inner_clean, outer_var) if has_inner else Integral(inner_clean, outer_var)
        has_closed = has_inner and not outer_res.has(Integral)
        answer = simplify(outer_res) if has_closed else outer_res
        return SolveResult(
            category="double_integral",
            label=classification.label,
            answer=answer,
            extra={
                "inner_var": inner_var,
                "outer_var": outer_var,
                "inner_limits": None,
                "outer_limits": None,
                "inner_result": inner_clean,
                "has_closed_form": has_closed,
                "is_numerical": False,
            },
        )

    (inner_var, l1, u1), (outer_var, l2, u2) = _order_double_bounds(problem)
    inner_res = simplify(integrate(problem.lhs, (inner_var, l1, u1)))
    outer_res = simplify(integrate(inner_res, (outer_var, l2, u2)))
    is_numerical = False
    has_closed = not inner_res.has(Integral) and not outer_res.has(Integral)
    if outer_res.has(Integral):
        outer_res = N(Integral(problem.lhs, (inner_var, l1, u1), (outer_var, l2, u2)), 8)
        is_numerical = True
    return SolveResult(
        category="double_integral",
        label=classification.label,
        answer=outer_res,
        extra={
            "inner_var": inner_var,
            "outer_var": outer_var,
            "inner_limits": (l1, u1),
            "outer_limits": (l2, u2),
            "inner_result": inner_res,
            "has_closed_form": has_closed,
            "is_numerical": is_numerical,
        },
    )


def solve_basic_problem(
    problem: ParsedProblem,
    classification: ProblemClassification,
) -> SolveResult:
    """Solve a double integral, integral, partial derivative, derivative, system, equation, or expression."""
    if classification.category == "double_integral":
        return _solve_double_integral(problem, classification)

    if classification.category == "integral":
        target = problem.target_var or (
            problem.variables[0] if problem.variables else Symbol("x")
        )
        raw_antideriv = integrate(problem.lhs, target)
        has_closed_antideriv = not raw_antideriv.has(Integral)
        if not has_closed_antideriv:
            matched = match_exp_cancellation(problem.lhs, target)
            if matched is not None:
                raw_antideriv = matched[2]
                has_closed_antideriv = True
        antideriv = simplify(raw_antideriv) if has_closed_antideriv else None

        if problem.limits is None:
            return SolveResult(
                category="integral",
                label=classification.label,
                answer=antideriv if has_closed_antideriv else raw_antideriv,
                extra={
                    "variable": target,
                    "limits": None,
                    "has_closed_form": has_closed_antideriv,
                    "is_numerical": False,
                    "antiderivative": antideriv,
                },
            )

        lower, upper = problem.limits
        definite_val = simplify(integrate(problem.lhs, (target, lower, upper)))
        if definite_val.has(Integral):
            num_val = N(Integral(problem.lhs, (target, lower, upper)), 8)
            return SolveResult(
                category="integral",
                label=classification.label,
                answer=num_val,
                extra={
                    "variable": target,
                    "limits": (lower, upper),
                    "has_closed_form": False,
                    "is_numerical": True,
                    "antiderivative": antideriv,
                },
            )

        return SolveResult(
            category="integral",
            label=classification.label,
            answer=definite_val,
            extra={
                "variable": target,
                "limits": (lower, upper),
                "has_closed_form": True,
                "is_numerical": False,
                "antiderivative": antideriv,
            },
        )

    if classification.category == "partial_derivative":
        if len(problem.wrt_vars) > 1:
            answer = simplify(diff(problem.lhs, *problem.wrt_vars))
            return SolveResult(
                category="partial_derivative",
                label=classification.label,
                answer=answer,
                extra={"mode": "mixed", "wrt_vars": problem.wrt_vars},
            )
        if problem.target_var is not None or len(problem.variables) <= 1:
            target = problem.target_var or (
                problem.variables[0] if problem.variables else Symbol("x")
            )
            answer = simplify(diff(problem.lhs, target))
            constants = [v for v in problem.variables if v != target]
            return SolveResult(
                category="partial_derivative",
                label=classification.label,
                answer=answer,
                extra={"mode": "single", "variable": target, "constants": constants},
            )
        partials = {var: simplify(diff(problem.lhs, var)) for var in problem.variables}
        return SolveResult(
            category="partial_derivative",
            label=classification.label,
            answer=partials,
            extra={"mode": "all", "variables": problem.variables},
        )

    if classification.category == "derivative":
        target = problem.target_var or (
            problem.variables[0] if problem.variables else Symbol("x")
        )
        raw_derivative = diff(problem.lhs, target)
        simplified_derivative = simplify(raw_derivative)
        return SolveResult(
            category="derivative",
            label=classification.label,
            answer=simplified_derivative,
            extra={"variable": target, "raw_derivative": raw_derivative},
        )

    if classification.category == "system":
        equations = [Eq(lhs, rhs) for lhs, rhs in problem.equations]
        solutions = solve(equations, problem.variables, dict=True)
        return SolveResult(
            category="system",
            label=classification.label,
            answer=solutions,
            extra={"variables": problem.variables},
        )

    if classification.category == "equation":
        target = problem.variables[0]
        equation = Eq(problem.lhs, problem.rhs)
        roots = solve(equation, target)
        factored = factor(problem.lhs - problem.rhs)
        return SolveResult(
            category=classification.category,
            label=classification.label,
            answer=roots,
            extra={"variable": target, "factored": factored},
        )

    if classification.category == "equality_check":
        is_equal = simplify(problem.lhs - problem.rhs) == 0
        return SolveResult(
            category=classification.category,
            label=classification.label,
            answer=is_equal,
            extra={
                "lhs_simplified": simplify(problem.lhs),
                "rhs_simplified": simplify(problem.rhs),
            },
        )

    simplified = simplify(problem.lhs)
    expanded = expand(problem.lhs)
    return SolveResult(
        category=classification.category,
        label=classification.label,
        answer=simplified,
        extra={"expanded": expanded},
    )
