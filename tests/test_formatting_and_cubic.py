"""Tests for clean Unicode √ / ∛ / superscript formatting and cubic equation detection."""

from mathbridge.classifier.problem_classifier import classify_problem
from mathbridge.main import solve_text
from mathbridge.parser.expression_parser import parse_math_input


def test_cubic_not_mislabeled_as_quadratic() -> None:
    problem = parse_math_input("x^3 + 3x^2 + 5x = 86")
    classification = classify_problem(problem)
    assert classification.label == "Cubic Equation"


def test_cubic_output_uses_sqrt_symbol_and_spaced_roots() -> None:
    output = solve_text("x^3 + 3x^2 + 5x = 86")
    assert "Detected : Cubic Equation" in output
    assert "sqrt(" not in output
    assert "√" in output
    assert "∛(" in output
    assert "Answers  :" in output
    assert "  1. x = " in output
    assert "  2. x = " in output
    assert "  3. x = " in output
    assert "≈ 3.3155" in output
    assert "Verified : True" in output


def test_quadratic_irrational_roots_show_sqrt_symbol_and_approx() -> None:
    output = solve_text("x^2 + 2x - 1 = 0")
    assert "sqrt(" not in output
    assert "√2" in output
    assert "≈" in output
    assert "Verified : True" in output
