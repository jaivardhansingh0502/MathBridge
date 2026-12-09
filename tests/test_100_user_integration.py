"""100 user-supplied integration test cases (basic, IBP, partial fractions, special, definite, and invalid)."""

import pytest
from sympy import Symbol, integrate, simplify

from mathbridge.classifier.problem_classifier import classify_problem
from mathbridge.parser.expression_parser import parse_math_input
from mathbridge.solver.basic_solver import solve_basic_problem
from mathbridge.steps.step_generator import generate_steps
from mathbridge.verification.verifier import verify_solution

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
    problem = parse_math_input(raw_input)
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)
    explanation = generate_steps(problem, classification, result)

    x = Symbol("x")
    assert classification.category == "integral"
    assert explanation.steps
    assert result.extra["has_closed_form"] is True
    assert verify_solution(problem, result) is True

    if problem.limits is not None:
        lower, upper = problem.limits
        expected = simplify(integrate(problem.lhs, (x, lower, upper)))
        assert simplify(result.answer - expected) == 0


@pytest.mark.parametrize("raw_input", INVALID_USER_INTEGRALS)
def test_3_invalid_user_integrals_rejected_safely(raw_input: str) -> None:
    with pytest.raises(ValueError):
        parse_math_input(raw_input)
