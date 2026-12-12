"""Tests for indefinite and definite integration, u-substitution, IBP, and verification."""

import pytest
from sympy import Symbol, cos, diff, exp, integrate, log, pi, simplify, sin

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


VALID_USER_INTEGRALS = [
    "integrate x",
    "integrate x^2",
    "integrate x^5",
    "integrate 7x^3",
    "integrate 5x^4 + 3x^2 - 7",
    "integrate 1",
    "integrate 0",
    "integrate sqrt(x)",
    "integrate 1/x",
    "integrate x^(-3)",
    "integrate e^x",
    "integrate 5e^x",
    "integrate e^(2x)",
    "integrate 3^x",
    "integrate 2^x",
    "integrate ln(x)",
    "integrate log(x)",
    "integrate x*e^x",
    "integrate x*ln(x)",
    "integrate ln(x)/x",
    "integrate sin(x)",
    "integrate cos(x)",
    "integrate tan(x)",
    "integrate sec^2(x)",
    "integrate csc^2(x)",
    "integrate sec(x)*tan(x)",
    "integrate sin^2(x)",
    "integrate cos^2(x)",
    "integrate sin(x)*cos(x)",
    "integrate sin^2(x) + cos^2(x)",
    "integrate 2x*cos(x^2)",
    "integrate 3x^2*e^(x^3)",
    "integrate cos(5x)",
    "integrate sin(7x)",
    "integrate 1/(2x+3)",
    "integrate x/(x^2+1)",
    "integrate 2x/(x^2+5)",
    "integrate e^(sin(x))*cos(x)",
    "integrate 1/sqrt(1-x^2)",
    "integrate x^3*sqrt(x^4+1)",
    "integrate x*sin(x)",
    "integrate x*cos(x)",
    "integrate x*e^x",
    "integrate x^2*e^x",
    "integrate x^2*sin(x)",
    "integrate x^2*cos(x)",
    "integrate x*ln(x)",
    "integrate x^3*ln(x)",
    "integrate e^x*sin(x)",
    "integrate e^x*cos(x)",
    "integrate 1/(x^2+1)",
    "integrate 1/(x^2-1)",
    "integrate 1/(x^2+4)",
    "integrate 1/(x^2-4)",
    "integrate (2x+3)/(x^2+3x+2)",
    "integrate 1/(x^2+3x+2)",
    "integrate (x+1)/(x^2+2x+5)",
    "integrate 1/(x^2+2x+2)",
    "integrate (3x+1)/(x^2+2x+1)",
    "integrate 1/(x^3+x)",
    "integrate tan^2(x)",
    "integrate cot^2(x)",
    "integrate sec(x)",
    "integrate csc(x)",
    "integrate sin^3(x)",
    "integrate cos^3(x)",
    "integrate sin^4(x)",
    "integrate cos^4(x)",
    "integrate sqrt(1-x^2)",
    "integrate sqrt(x^2+1)",
    "integrate e^(-x^2)",
    "integrate e^(x^2)",
    "integrate sin(x^2)",
    "integrate cos(x^2)",
    "integrate sin(x)/x",
    "integrate e^x/x",
    "integrate 1/ln(x)",
    "integrate e^(x^3)",
    "integrate cos(x^2)/x",
    "integrate sqrt(1+x^4)",
    "integrate 1/sqrt(1-x^4)",
    "integrate 1/sqrt(1+x^4)",
    "integrate e^(x^2)/x",
    "integrate ln(ln(x))",
    "integrate 1/sqrt(1+x^2)",
    "integrate x^2 from 0 to 2",
    "integrate x^3 from 0 to 5",
    "integrate sin(x) from 0 to pi",
    "integrate cos(x) from 0 to pi/2",
    "integrate e^x from 0 to 1",
    "integrate 1/x from 1 to 5",
    "integrate x^2 + 2x from 0 to 3",
    "integrate sin^2(x) from 0 to pi",
    "integrate x from -2 to 2",
    "integrate 1/sqrt(1-x^2) from 0 to 1",
    "integrate x^0",
    "integrate 1/x^2",
]

INVALID_USER_INTEGRALS = [
    "integrate 1/(x-x)",
    "integrate undefined",
    "integrate sin(x) +",
]


def test_total_user_integral_cases_is_100() -> None:
    assert len(VALID_USER_INTEGRALS) + len(INVALID_USER_INTEGRALS) == 100


@pytest.mark.parametrize("raw_input", VALID_USER_INTEGRALS)
def test_97_valid_user_integrals_and_verify(raw_input: str) -> None:
    problem, classification, result, explanation, verified = _solve_integral(raw_input)

    x = Symbol("x")
    assert classification.category == "integral"
    assert explanation.steps
    assert result.extra["has_closed_form"] is True
    assert verified is True

    if problem.limits is not None:
        lower, upper = problem.limits
        expected = simplify(integrate(problem.lhs, (x, lower, upper)))
        assert simplify(result.answer - expected) == 0


@pytest.mark.parametrize("raw_input", INVALID_USER_INTEGRALS)
def test_3_invalid_user_integrals_rejected_safely(raw_input: str) -> None:
    with pytest.raises(ValueError):
        parse_math_input(raw_input)


def test_attached_dx_notation_parsed_without_splitting_d() -> None:
    _, _, res, _, ok = _solve_integral("integrate sin(x)dx")
    x = Symbol("x")
    assert simplify(res.answer + cos(x)) == 0
    assert ok is True


def test_divergent_definite_integral_reports_unverified() -> None:
    out = solve_text("integrate 1/x from -1 to 1")
    assert "Divergent / Undefined" in out
    assert "Verified : False" in out


def test_indefinite_abs_integral_solves_over_reals() -> None:
    _, _, res, _, ok = _solve_integral("integrate abs(x)")
    assert res.extra["has_closed_form"] is True
    assert ok is True

