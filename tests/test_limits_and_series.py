"""Tests for symbolic limits (two-sided, one-sided, infinity, DNE) and Taylor/Maclaurin series."""

import pytest
from sympy import E, Rational, oo, pi, simplify, sympify

from mathbridge.classifier.problem_classifier import classify_problem
from mathbridge.main import solve_text
from mathbridge.parser.expression_parser import parse_math_input
from mathbridge.solver.basic_solver import solve_basic_problem
from mathbridge.verification.verifier import verify_solution


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("limit x^2 + 3*x as x -> 2", 10),
        ("limit sin(x)/x as x -> 0", 1),
        ("limit (1 - cos(x))/x^2 as x -> 0", Rational(1, 2)),
        ("limit (x^2 - 9)/(x - 3) as x -> 3", 6),
        ("limit (1 + 1/x)^x as x -> oo", E),
        ("limit (3*x^2 + 2*x)/(x^2 - 5) as x -> oo", 3),
        ("lim e^x as x -> -oo", 0),
        ("limit 1/x as x -> 0+", oo),
        ("limit 1/x as x -> 0-", -oo),
        ("limit 1/x^2 as x -> 0", oo),
        ("limit (e^x - 1)/x as x -> 0", 1),
        ("limit tan(x)/x as x -> 0", 1),
        ("limit x*ln(x) as x -> 0+", 0),
    ],
)
def test_limit_cases_solve_and_verify(command: str, expected) -> None:
    problem = parse_math_input(command)
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)

    assert result.category == "limit"
    assert result.extra["exists"] is True
    if expected in (oo, -oo):
        assert result.answer == expected
    else:
        assert simplify(result.answer - expected) == 0
    assert verify_solution(problem, result) is True


@pytest.mark.parametrize(
    "command",
    [
        "limit 1/x as x -> 0",
        "limit abs(x)/x as x -> 0",
        "limit sin(1/x) as x -> 0",
        "limit sin(x) as x -> oo",
    ],
)
def test_limit_does_not_exist_detected_honestly(command: str) -> None:
    problem = parse_math_input(command)
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)

    assert result.extra["exists"] is False
    assert result.answer is None
    output = solve_text(command)
    assert "Does Not Exist" in output
    assert "Verified : True" in output


@pytest.mark.parametrize(
    ("command", "expected_poly"),
    [
        ("taylor sin(x) order 6", "x - x**3/6 + x**5/120"),
        ("taylor cos(x) degree 4", "1 - x**2/2 + x**4/24"),
        ("maclaurin e^x order 4", "1 + x + x**2/2 + x**3/6"),
        ("taylor 1/(1 - x) degree 4", "1 + x + x**2 + x**3 + x**4"),
        ("taylor ln(x) around x = 1 order 4", "(x - 1) - (x - 1)**2/2 + (x - 1)**3/3"),
        ("series exp(-x) around x = 0 degree 3", "1 - x + x**2/2 - x**3/6"),
    ],
)
def test_taylor_and_maclaurin_series_solve_and_verify(command: str, expected_poly: str) -> None:
    problem = parse_math_input(command)
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)

    assert result.category == "taylor"
    assert simplify(result.answer - sympify(expected_poly)) == 0
    assert verify_solution(problem, result) is True
    output = solve_text(command)
    assert "Verified : True" in output


def test_limit_and_taylor_validation_errors() -> None:
    with pytest.raises(ValueError, match="target point"):
        parse_math_input("limit sin(x)/x")
    with pytest.raises(ValueError, match="at least 1"):
        parse_math_input("taylor sin(x) order 0")


def test_taylor_pole_at_center_raises_clear_error() -> None:
    with pytest.raises(ValueError, match="singularity or pole"):
        solve_text("taylor 1/x around x = 0")

