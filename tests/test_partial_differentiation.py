"""Tests for partial differentiation (single variable, all gradient partials, and mixed)."""

import pytest
from sympy import Symbol, cos, exp, simplify, sin

from mathbridge.classifier.problem_classifier import classify_problem
from mathbridge.main import solve_text
from mathbridge.parser.expression_parser import parse_math_input
from mathbridge.solver.basic_solver import solve_basic_problem
from mathbridge.steps.step_generator import generate_steps
from mathbridge.verification.verifier import verify_solution


def _solve_partial(raw: str):
    problem = parse_math_input(raw)
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)
    explanation = generate_steps(problem, classification, result)
    verified = verify_solution(problem, result)
    return problem, classification, result, explanation, verified


def test_partial_wrt_single_variable() -> None:
    x, y = Symbol("x"), Symbol("y")
    _, cls, res, exp_steps, ok = _solve_partial("partial x^2*y + y^3 wrt x")
    assert cls.category == "partial_derivative"
    assert res.answer == 2 * x * y
    assert any("treat y as constant" in s for s in exp_steps.steps)
    assert ok is True


def test_partial_all_variables_when_wrt_omitted() -> None:
    x, y = Symbol("x"), Symbol("y")
    _, cls, res, exp_steps, ok = _solve_partial("partial x^2*y + y^3")
    assert cls.label == "Partial Differentiation"
    assert res.extra["mode"] == "all"
    assert res.answer[x] == 2 * x * y
    assert simplify(res.answer[y] - (x**2 + 3 * y**2)) == 0
    assert "Gradient" in exp_steps.method
    assert ok is True


def test_del_notation_and_unicode_partial_symbol() -> None:
    x, y = Symbol("x"), Symbol("y")
    _, _, res1, _, ok1 = _solve_partial("del/del x sin(xy) + x^2")
    assert simplify(res1.answer - (y * cos(x * y) + 2 * x)) == 0
    assert ok1 is True

    _, _, res2, _, ok2 = _solve_partial("∂/∂y x^3 * e^(2y)")
    assert res2.answer == 2 * x**3 * exp(2 * y)
    assert ok2 is True


def test_mixed_second_order_partial_derivative() -> None:
    x, y = Symbol("x"), Symbol("y")
    _, _, res, exp_steps, ok = _solve_partial("partial x^3 * y^2 + sin(xy) wrt x, y")
    expected = 6 * x**2 * y + cos(x * y) - x * y * sin(x * y)
    assert simplify(res.answer - expected) == 0
    assert exp_steps.method == "Sequential Partial Differentiation"
    assert ok is True


def test_multivariable_diff_routes_to_partial() -> None:
    x, y = Symbol("x"), Symbol("y")
    _, cls, res, _, ok = _solve_partial("d/dy x^2 * y^3")
    assert cls.category == "partial_derivative"
    assert res.answer == 3 * x**2 * y**2
    assert ok is True


def test_partial_constant_variable_is_zero() -> None:
    output = solve_text("partial x^2 wrt y")
    assert "∂/∂y[x²] = 0" in output
    assert "Verified : True" in output


def test_partial_rejects_equals_sign() -> None:
    with pytest.raises(ValueError, match="not an '=' equation"):
        parse_math_input("partial x^2 + y = 5")
