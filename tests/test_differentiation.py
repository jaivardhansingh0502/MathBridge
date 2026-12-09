"""Tests for differentiation parsing, rules, steps, and verification."""

import pytest
from sympy import Symbol, cos, exp, simplify, sin, symbols

from mathbridge.classifier.problem_classifier import classify_problem
from mathbridge.main import solve_text
from mathbridge.parser.expression_parser import parse_math_input
from mathbridge.solver.basic_solver import solve_basic_problem
from mathbridge.steps.step_generator import generate_steps
from mathbridge.verification.verifier import verify_solution


def _solve_diff(raw: str):
    problem = parse_math_input(raw)
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)
    explanation = generate_steps(problem, classification, result)
    verified = verify_solution(problem, result)
    return problem, classification, result, explanation, verified


def test_power_and_sum_rule() -> None:
    x = Symbol("x")
    _, cls, res, exp_steps, ok = _solve_diff("diff x^3 + 3x^2 - 5")
    assert cls.category == "derivative"
    assert simplify(res.answer - (3 * x**2 + 6 * x)) == 0
    assert exp_steps.method == "Sum & Power / Term-by-Term Rule"
    assert ok is True


def test_product_rule() -> None:
    x = Symbol("x")
    _, _, res, exp_steps, ok = _solve_diff("diff x^3 * sin(x)")
    assert res.answer == x**2 * (x * cos(x) + 3 * sin(x))
    assert exp_steps.method == "Product Rule"
    assert ok is True


def test_quotient_rule() -> None:
    x = Symbol("x")
    _, _, res, exp_steps, ok = _solve_diff("diff sin(x) / x")
    assert res.answer == (x * cos(x) - sin(x)) / x**2
    assert exp_steps.method == "Quotient Rule"
    assert ok is True


def test_chain_rule_power_and_trig_and_exp() -> None:
    x = Symbol("x")
    _, _, res1, exp1, ok1 = _solve_diff("diff (x^2 + 1)^4")
    assert res1.answer == 8 * x * (x**2 + 1) ** 3
    assert exp1.method == "Chain Rule + Power Rule"
    assert ok1 is True

    _, _, res2, exp2, ok2 = _solve_diff("diff sin(3x)")
    assert res2.answer == 3 * cos(3 * x)
    assert exp2.method == "Chain Rule"
    assert ok2 is True

    _, _, res3, exp3, ok3 = _solve_diff("diff e^(2x)")
    assert res3.answer == 2 * exp(2 * x)
    assert exp3.method == "Chain Rule"
    assert ok3 is True


def test_trig_derivative_and_constant() -> None:
    x = Symbol("x")
    _, _, res_trig, exp_trig, ok_trig = _solve_diff("diff cos(x)")
    assert res_trig.answer == -sin(x)
    assert exp_trig.method == "Trigonometric Derivative"
    assert ok_trig is True

    _, _, res_const, exp_const, ok_const = _solve_diff("diff 7")
    assert res_const.answer == 0
    assert exp_const.method == "Constant Derivative Rule"
    assert ok_const is True


def test_d_dx_and_custom_variable() -> None:
    t = symbols("t")
    _, _, res, _, ok = _solve_diff("d/dt t^3 + 2t")
    assert res.answer == 3 * t**2 + 2
    assert ok is True

    output = solve_text("diff t^2 wrt t")
    assert "d/dt[t²] = 2t" in output
    assert "Verified : True" in output


def test_diff_rejects_equals_sign() -> None:
    with pytest.raises(ValueError, match="not an '=' equation"):
        parse_math_input("diff x^2 = 4")
