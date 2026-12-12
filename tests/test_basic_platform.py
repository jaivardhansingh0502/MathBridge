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
    assert "x² + 4x + 4" in output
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


def test_solve_prefix_supported_for_equations_and_systems() -> None:
    assert "x = 3" in solve_text("solve 2x + 4 = 10")
    out_quad = solve_text("solve x^2 - 5x + 6 = 0")
    assert "x = 2" in out_quad and "x = 3" in out_quad and "Verified : True" in out_quad
    out_sys = solve_text("solve x + y = 5, x - y = 1")
    assert "x = 3,  y = 2" in out_sys and "Verified : True" in out_sys
    with pytest.raises(ValueError, match="requires '='"):
        parse_math_input("solve 2x + 4")


def test_algebraic_identity_vs_contradiction() -> None:
    id_out = solve_text("x + 1 = x + 1")
    assert "algebraic identity" in id_out
    assert "Verified : True" in id_out

    bad_out = solve_text("x + 1 = x + 5")
    assert "Answer   : No solution" in bad_out
    assert "Inconsistent Equation Analysis" in bad_out
    assert "Verified : False" in bad_out


def test_decimal_quadratic_verifies_true_and_formats_cleanly() -> None:
    output = solve_text("0.1*x^2 + 0.3*x + 0.2 = 0")
    assert "(a=0.1, b=0.3, c=0.2)" in output
    assert "Verified : True" in output


def test_abs_equation_solves_over_reals_without_crash() -> None:
    output = solve_text("abs(x - 2) = 3")
    assert "x = -1" in output
    assert "x = 5" in output
    assert "Verified : True" in output

    empty_out = solve_text("abs(x) = -1")
    assert "Answer   : No solution" in empty_out

