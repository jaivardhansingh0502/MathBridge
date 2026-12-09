"""Tests for indefinite and definite integration, u-substitution, IBP, and verification."""

import pytest
from sympy import Symbol, cos, diff, exp, log, pi, simplify, sin

from mathbridge.classifier.problem_classifier import classify_problem
from mathbridge.main import solve_text
from mathbridge.parser.expression_parser import parse_math_input
from mathbridge.solver.basic_solver import solve_basic_problem
from mathbridge.steps.step_generator import generate_steps
from mathbridge.verification.verifier import verify_solution


def _solve_integral(raw: str):
    problem = parse_math_input(raw)
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)
    explanation = generate_steps(problem, classification, result)
    verified = verify_solution(problem, result)
    return problem, classification, result, explanation, verified


def test_basic_power_and_sum_integration() -> None:
    x = Symbol("x")
    _, cls, res, exp_steps, ok = _solve_integral("integrate x^3 + 2x")
    assert cls.label == "Indefinite Integration"
    assert simplify(res.answer - (x**4 / 4 + x**2)) == 0
    assert exp_steps.method == "Sum & Power / Term-by-Term Integration"
    assert ok is True


def test_integration_by_parts_x_cos_x() -> None:
    x = Symbol("x")
    _, _, res, exp_steps, ok = _solve_integral("integrate x*cos(x)")
    assert simplify(res.answer - (x * sin(x) + cos(x))) == 0
    assert exp_steps.method == "Integration by Parts"
    assert ok is True

    output = solve_text("integrate x*cos(x)")
    assert "+ C" in output
    assert "Verified : True" in output


def test_integration_by_parts_x2_exp_x() -> None:
    x = Symbol("x")
    _, _, res, exp_steps, ok = _solve_integral("integrate x^2 * e^x dx")
    assert simplify(res.answer - exp(x) * (x**2 - 2 * x + 2)) == 0
    assert exp_steps.method == "Integration by Parts"
    assert ok is True


def test_u_substitution_patterns() -> None:
    x = Symbol("x")
    _, _, res1, exp1, ok1 = _solve_integral("integrate 2x * cos(x^2)")
    assert simplify(res1.answer - sin(x**2)) == 0
    assert exp1.method == "u-Substitution"
    assert ok1 is True

    _, _, res2, exp2, ok2 = _solve_integral("integrate (3x + 1)^4")
    assert simplify(diff(res2.answer - (3 * x + 1) ** 5 / 15, x)) == 0
    assert exp2.method == "u-Substitution"
    assert ok2 is True


def test_trig_and_ln_integration() -> None:
    x = Symbol("x")
    _, _, res1, exp1, ok1 = _solve_integral("integrate sin(x)")
    assert res1.answer == -cos(x)
    assert exp1.method == "Trigonometric Integration"
    assert ok1 is True

    _, _, res2, exp2, ok2 = _solve_integral("integrate ln(x)")
    assert simplify(res2.answer - (x * log(x) - x)) == 0
    assert exp2.method == "Integration by Parts"
    assert ok2 is True


def test_definite_integration_with_pi_and_polynomial() -> None:
    _, cls1, res1, exp1, ok1 = _solve_integral("integrate sin(x) from 0 to pi")
    assert cls1.label == "Definite Integration"
    assert res1.answer == 2
    assert "Definite Integration" in exp1.method
    assert ok1 is True

    _, _, res2, _, ok2 = _solve_integral("integrate x^2 from 0 to 3")
    assert res2.answer == 9
    assert ok2 is True


def test_non_elementary_integral_handled_safely() -> None:
    _, _, res, exp_steps, ok = _solve_integral("integrate x^x")
    assert res.extra["has_closed_form"] is False
    assert exp_steps.method == "Non-Elementary Integral"
    assert ok is False


def test_special_function_integral_erf_explained_honestly() -> None:
    output = solve_text("integrate e^(-x^2)")
    assert "Special Function Integral (Non-Elementary)" in output
    assert "Error Function erf" in output
    assert "√π" in output
    assert "Verified : True" in output


def test_function_power_notation_like_sec2_x() -> None:
    from sympy import tan

    x = Symbol("x")
    _, _, res1, _, ok1 = _solve_integral("integrate sec^2(x)")
    assert simplify(res1.answer - tan(x)) == 0
    assert ok1 is True

    _, _, res2, _, ok2 = _solve_integral("integrate sin^2(x) + cos^2(x)")
    assert simplify(res2.answer - x) == 0
    assert ok2 is True

    poly = parse_math_input("x^2(x + 1)")
    assert simplify(poly.lhs - (x**3 + x**2)) == 0


def test_integral_validation_errors() -> None:
    with pytest.raises(ValueError, match="not an '=' equation"):
        parse_math_input("integrate x^2 = 4")
    with pytest.raises(ValueError, match="requires both bounds"):
        parse_math_input("integrate x^2 from 0")
