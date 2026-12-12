"""Tests for indefinite and definite double integration (rectangular & variable-bound regions)."""

import pytest
from sympy import E, Symbol, cos, pi, simplify

from mathbridge.classifier.problem_classifier import classify_problem
from mathbridge.main import solve_text
from mathbridge.parser.expression_parser import parse_math_input
from mathbridge.solver.basic_solver import solve_basic_problem
from mathbridge.steps.step_generator import generate_steps
from mathbridge.verification.verifier import verify_solution


def _solve_double(raw: str):
    problem = parse_math_input(raw)
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)
    explanation = generate_steps(problem, classification, result)
    verified = verify_solution(problem, result)
    return problem, classification, result, explanation, verified


def test_indefinite_double_integral_polynomial() -> None:
    x, y = Symbol("x"), Symbol("y")
    _, cls, res, exp_steps, ok = _solve_double("double integrate x*y")
    assert cls.category == "double_integral"
    assert cls.label == "Indefinite Double Integration"
    assert simplify(res.answer - (x**2 * y**2) / 4) == 0
    assert exp_steps.method == "Iterated Indefinite Double Integration"
    assert ok is True


def test_indefinite_double_integral_with_dx_dy_syntax() -> None:
    x, y = Symbol("x"), Symbol("y")
    _, cls, res, _, ok = _solve_double("integrate x*sin(y) dx dy")
    assert cls.category == "double_integral"
    assert simplify(res.answer - (-x**2 * cos(y) / 2)) == 0
    assert ok is True


def test_definite_double_integral_rectangular_named_bounds() -> None:
    _, cls, res, exp_steps, ok = _solve_double("double integrate x*y from x = 0 to 2, y = 0 to 3")
    assert cls.label == "Definite Double Integration"
    assert res.answer == 9
    assert exp_steps.method == "Iterated Definite Double Integration"
    assert ok is True


def test_definite_double_integral_unnamed_bounds_with_wrt() -> None:
    _, _, res, _, ok = _solve_double("double integrate x + y from 0 to 1, 0 to 2 wrt x, y")
    assert res.answer == 3
    assert ok is True


def test_triangular_variable_bounds_auto_ordered() -> None:
    _, _, res1, _, ok1 = _solve_double("double integrate x*y from x = 0 to y, y = 0 to 1")
    _, _, res2, _, ok2 = _solve_double("double integrate x*y from y = 0 to 1, x = 0 to y")
    assert res1.answer == 1 / 8 or str(res1.answer) == "1/8"
    assert res1.answer == res2.answer
    assert ok1 is True and ok2 is True


def test_quarter_circle_area_double_integral() -> None:
    _, _, res, _, ok = _solve_double("double integrate 1 from x = 0 to 1, y = 0 to sqrt(1 - x^2)")
    assert simplify(res.answer - pi / 4) == 0
    assert ok is True


def test_exponential_double_integral_over_unit_square() -> None:
    _, _, res, _, ok = _solve_double("double integrate e^(x + y) from x = 0 to 1, y = 0 to 1")
    assert simplify(res.answer - (E - 1) ** 2) == 0
    assert ok is True


def test_double_integral_cli_output() -> None:
    output = solve_text("double integrate x*y from x = 0 to y, y = 0 to 1")
    assert "Detected : Definite Double Integration" in output
    assert "1 / 8" in output
    assert "Verified : True" in output


def test_double_integral_validation_errors() -> None:
    with pytest.raises(ValueError, match="not an '=' equation"):
        parse_math_input("double integrate x*y = 5")
    with pytest.raises(ValueError, match="2 bound pairs"):
        parse_math_input("double integrate x*y from x = 0 to 1")
    with pytest.raises(ValueError, match="circularly"):
        problem = parse_math_input("double integrate 1 from x = 0 to y, y = 0 to x")
        solve_basic_problem(problem, classify_problem(problem))


def test_attached_double_diffs_and_duplicate_wrt_rejected() -> None:
    x, y = Symbol("x"), Symbol("y")
    _, _, res, _, ok = _solve_double("double integrate (x*y)dx dy")
    assert simplify(res.answer - (x**2 * y**2) / 4) == 0
    assert ok is True

    with pytest.raises(ValueError, match="must be distinct"):
        problem = parse_math_input("double integrate x*y wrt x, x")
        solve_basic_problem(problem, classify_problem(problem))


def test_float_rational_double_integral_falls_back_to_quadrature() -> None:
    problem = parse_math_input("double integrate 1/(x^2 + y^2 + 0.2) from x = -1 to 1, y = -1 to 1")
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)
    assert abs(float(result.answer) - 6.2225762) < 1e-4
    assert verify_solution(problem, result) is True


