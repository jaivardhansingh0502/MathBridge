"""Tests for the simple terminal math platform (squares, powers, and '=' equations)."""

import pytest

from mathbridge.classifier.problem_classifier import classify_problem
from mathbridge.main import solve_text
from mathbridge.parser.expression_parser import parse_math_input
from mathbridge.solver.basic_solver import solve_basic_problem
from mathbridge.verification.verifier import verify_solution


def test_numeric_squares_expression() -> None:
    problem = parse_math_input("3^2 + 4^2")
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)

    assert classification.category == "expression"
    assert classification.has_square is True
    assert result.answer == 25
    assert verify_solution(problem, result) is True


def test_algebraic_square_expansion() -> None:
    output = solve_text("(x + 2)^2")
    assert "Square / Power Expression" in output
    assert "x**2 + 4*x + 4" in output
    assert "Verified : True" in output


def test_linear_equation_with_implicit_multiplication() -> None:
    problem = parse_math_input("2x + 4 = 10")
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)

    assert classification.category == "equation"
    assert result.answer == [3]
    assert verify_solution(problem, result) is True


def test_quadratic_equation_detection_and_solve() -> None:
    problem = parse_math_input("x^2 + 5x + 6 = 0")
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)

    assert classification.label == "Quadratic Equation"
    assert set(result.answer) == {-3, -2}
    assert verify_solution(problem, result) is True


def test_equality_check() -> None:
    output = solve_text("3^2 + 4^2 = 5^2")
    assert "Detected : Equality Check" in output
    assert "Answer   : True" in output


def test_invalid_multiple_equals_raises() -> None:
    with pytest.raises(ValueError, match="Only one '='"):
        parse_math_input("x = 2 = 3")
