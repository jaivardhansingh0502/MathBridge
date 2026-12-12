"""Tests for 1st/2nd-order Ordinary Differential Equations (ODEs) and Initial Value Problems (IVPs)."""

import pytest
from sympy import cos, exp, simplify

from mathbridge.classifier.problem_classifier import classify_problem
from mathbridge.main import solve_text
from mathbridge.parser.expression_parser import parse_math_input
from mathbridge.solver.basic_solver import solve_basic_problem
from mathbridge.verification.verifier import verify_solution


@pytest.mark.parametrize(
    ("command", "expected_rhs"),
    [
        ("y' + 2y = 0, y(0) = 3", "3*exp(-2*x)"),
        ("solve y' - y = 0, y(0) = 5", "5*exp(x)"),
        ("dy/dx = 3*x^2, y(0) = 2", "x**3 + 2"),
        ("y' + y = e^x, y(0) = 1", "(exp(2*x) + 1)*exp(-x)/2"),
        ("y'' + y = 0, y(0) = 1, y'(0) = 0", "cos(x)"),
        ("y'' - 5*y' + 6*y = 0, y(0) = 2, y'(0) = 5", "exp(2*x) + exp(3*x)"),
        ("dy/dt + 4*y = 0, y(0) = 2", "2*exp(-4*t)"),
    ],
)
def test_ode_ivps_match_exact_solution_and_verify(command: str, expected_rhs: str) -> None:
    from sympy import sympify

    problem = parse_math_input(command)
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)

    assert result.category == "ode"
    assert simplify(result.answer.rhs - sympify(expected_rhs)) == 0
    assert verify_solution(problem, result) is True
    output = solve_text(command)
    assert "Verified : True" in output


@pytest.mark.parametrize(
    "command",
    [
        "y' + 2y = 0",
        "y' = x*y",
        "dy/dx + y/x = x",
        "y'' - 4y' + 4y = 0",
        "y'' + 9y = 0",
        "ode y''' - y = 0",
        "solve d^2y/dx^2 - y = 0",
    ],
)
def test_general_odes_solve_and_verify(command: str) -> None:
    problem = parse_math_input(command)
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)

    assert result.category == "ode"
    assert verify_solution(problem, result) is True
    output = solve_text(command)
    assert "Differential Equation" in output
    assert "Verified : True" in output


def test_ode_validation_errors() -> None:
    with pytest.raises(ValueError, match="single '='"):
        parse_math_input("y' = 2y = 0")
    with pytest.raises(ValueError, match="Invalid initial condition"):
        parse_math_input("y' + y = 0, z(0) = 1")


def test_explicit_yx_derivative_and_clean_ic_step_formatting() -> None:
    out1 = solve_text("y'(x) + 2*y(x) = 0")
    assert "C1exp(-2x)" in out1
    assert "Verified : True" in out1

    out2 = solve_text("y'' + 4*y' + 4*y = 0, y(0) = 1, y'(0) = 0")
    assert "y'(0) = 0" in out2
    assert "Subs(" not in out2
    assert "Verified : True" in out2

