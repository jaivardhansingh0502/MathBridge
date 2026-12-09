"""Solve basic expressions, squares, and algebraic equations using SymPy."""

from dataclasses import dataclass
from typing import Any

from sympy import Eq, Symbol, diff, expand, factor, simplify, solve

from mathbridge.classifier.problem_classifier import ProblemClassification
from mathbridge.parser.expression_parser import ParsedProblem


@dataclass(frozen=True)
class SolveResult:
    """Output returned by the basic solver."""

    category: str
    label: str
    answer: Any
    extra: dict[str, Any]


def solve_basic_problem(
    problem: ParsedProblem,
    classification: ProblemClassification,
) -> SolveResult:
    """Solve a derivative, system of equations, equation, equality check, or expression."""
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
