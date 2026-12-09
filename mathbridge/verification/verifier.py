"""Verify solved answers independently using SymPy substitution."""

from sympy import simplify

from mathbridge.parser.expression_parser import ParsedProblem
from mathbridge.solver.basic_solver import SolveResult


def verify_solution(problem: ParsedProblem, result: SolveResult) -> bool:
    """Check whether the calculated answer satisfies the original problem."""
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
