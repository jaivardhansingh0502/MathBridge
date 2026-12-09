"""Tests for the step-by-step explanation generator."""

from mathbridge.classifier.problem_classifier import classify_problem
from mathbridge.main import solve_text
from mathbridge.parser.expression_parser import parse_math_input
from mathbridge.solver.basic_solver import solve_basic_problem
from mathbridge.steps.step_generator import generate_steps


def _explain(raw: str):
    problem = parse_math_input(raw)
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)
    return generate_steps(problem, classification, result)


def test_linear_equation_steps() -> None:
    explanation = _explain("2x + 4 = 10")
    assert explanation.method == "Linear Equation Isolation"
    assert any("Divide both sides by 2" in s for s in explanation.steps)
    assert explanation.steps[-1].endswith("x = 3")


def test_factorable_quadratic_steps() -> None:
    explanation = _explain("x^2 + 5x + 6 = 0")
    assert explanation.method == "Quadratic Factoring"
    assert any("Factor the quadratic expression" in s for s in explanation.steps)
    assert any("-3" in s and "-2" in s for s in explanation.steps)


def test_non_factorable_quadratic_uses_formula() -> None:
    explanation = _explain("x^2 + 2x - 1 = 0")
    assert explanation.method == "Quadratic Formula"
    assert any("discriminant" in s.lower() for s in explanation.steps)


def test_square_expression_steps() -> None:
    output = solve_text("(x + 2)^2")
    assert "Method   : Square Expansion & Simplification" in output
    assert "Steps    :" in output
    assert "x**2 + 4*x + 4" in output


def test_higher_degree_does_not_invent_steps() -> None:
    explanation = _explain("x^3 - 1 = 0")
    assert explanation.method == "Direct Symbolic Solve"
    assert any("not yet implemented" in s for s in explanation.steps)
