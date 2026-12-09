"""Tests for systems of equations and implicit variable splitting (e.g. xy = 6, x + y = 6)."""

from sympy import Symbol, sqrt

from mathbridge.classifier.problem_classifier import classify_problem
from mathbridge.main import solve_text
from mathbridge.parser.expression_parser import parse_math_input
from mathbridge.solver.basic_solver import solve_basic_problem
from mathbridge.verification.verifier import verify_solution


def test_xy_splits_into_x_times_y() -> None:
    problem = parse_math_input("xy = 6, x + y = 5")
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)

    x, y = Symbol("x"), Symbol("y")
    assert problem.variables == [x, y]
    assert classification.category == "system"
    assert classification.label == "Nonlinear System of Equations"
    assert {x: 2, y: 3} in result.answer
    assert {x: 3, y: 2} in result.answer
    assert verify_solution(problem, result) is True


def test_user_example_xy_6_and_x_plus_y_6() -> None:
    problem = parse_math_input("xy = 6 , x + y = 6")
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)

    x, y = Symbol("x"), Symbol("y")
    assert {x: 3 - sqrt(3), y: 3 + sqrt(3)} in result.answer
    assert {x: 3 + sqrt(3), y: 3 - sqrt(3)} in result.answer
    assert verify_solution(problem, result) is True

    output = solve_text("xy = 6 , x + y = 6")
    assert "Nonlinear System of Equations" in output
    assert "Verified : True" in output


def test_linear_system_of_two_equations() -> None:
    problem = parse_math_input("2x + y = 10, x - y = 2")
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)

    x, y = Symbol("x"), Symbol("y")
    assert classification.label == "Linear System of Equations"
    assert result.answer == [{x: 4, y: 2}]
    assert verify_solution(problem, result) is True


def test_inconsistent_system_returns_no_solution() -> None:
    output = solve_text("x + y = 5, x + y = 7")
    assert "Answer   : No solution" in output
    assert "Verified : False" in output


def test_function_names_not_split() -> None:
    problem = parse_math_input("sin(x) + sqrt(x)")
    assert problem.variables == [Symbol("x")]
