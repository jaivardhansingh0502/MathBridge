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


def solve_basic_problem(
    problem: ParsedProblem,
    classification: ProblemClassification,
) -> SolveResult:
    """Solve an integral, partial derivative, derivative, system, equation, or expression."""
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
