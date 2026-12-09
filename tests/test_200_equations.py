"""200 diverse parameterized test cases across linear, quadratic, systems, squares, and equalities."""

import pytest
from sympy import Symbol

from mathbridge.classifier.problem_classifier import classify_problem
from mathbridge.parser.expression_parser import parse_math_input
from mathbridge.solver.basic_solver import solve_basic_problem
from mathbridge.steps.step_generator import generate_steps
from mathbridge.verification.verifier import verify_solution


def _build_linear_cases() -> list[tuple[str, int]]:
    """Generate 50 linear equations ax + b = c with known integer solutions."""
    cases: list[tuple[str, int]] = []
    for i in range(1, 51):
        a = (i % 9) + 2
        x_val = (i % 15) - 7
        b = (i * 3) % 17 - 8
        c = a * x_val + b
        sign = "+" if b >= 0 else "-"
        cases.append((f"{a}x {sign} {abs(b)} = {c}", x_val))
    return cases


def _build_quadratic_cases() -> list[tuple[str, set[int]]]:
    """Generate 50 quadratic equations (x - r1)(x - r2) = 0 with known roots."""
    cases: list[tuple[str, set[int]]] = []
    for i in range(1, 51):
        r1 = (i % 11) - 5
        r2 = ((i * 2) % 11) - 5
        b = -(r1 + r2)
        c = r1 * r2
        b_part = f"+ {b}x" if b > 0 else (f"- {abs(b)}x" if b < 0 else "")
        c_part = f"+ {c}" if c > 0 else (f"- {abs(c)}" if c < 0 else "")
        eq = f"x^2 {b_part} {c_part} = 0".replace("  ", " ")
        cases.append((eq, {r1, r2}))
    return cases


def _build_linear_system_cases() -> list[tuple[str, int, int]]:
    """Generate 25 solvable 2-variable linear systems with known (x, y)."""
    cases: list[tuple[str, int, int]] = []
    for i in range(1, 26):
        x_val = (i % 9) - 4
        y_val = ((i + 3) % 9) - 4
        a1, b1 = (i % 4) + 1, ((i + 1) % 3) + 1
        a2, b2 = ((i + 2) % 3) + 1, -(((i + 1) % 4) + 1)
        c1 = a1 * x_val + b1 * y_val
        c2 = a2 * x_val + b2 * y_val
        eq = f"{a1}x + {b1}y = {c1}, {a2}x - {abs(b2)}y = {c2}"
        cases.append((eq, x_val, y_val))
    return cases


def _build_nonlinear_system_cases() -> list[tuple[str, int, int]]:
    """Generate 25 nonlinear systems of the form xy = p, x + y = s."""
    cases: list[tuple[str, int, int]] = []
    for i in range(1, 26):
        x_val = (i % 7) + 1
        y_val = ((i * 2) % 8) + 2
        cases.append((f"xy = {x_val * y_val}, x + y = {x_val + y_val}", x_val, y_val))
    return cases


def _build_square_expression_cases() -> list[tuple[str, int]]:
    """Generate 25 numeric square expressions a^2 + b^2."""
    return [(f"{i}^2 + {i + 1}^2", i**2 + (i + 1) ** 2) for i in range(1, 26)]


def _build_equality_check_cases() -> list[tuple[str, bool]]:
    """Generate 25 equality checks (alternating true and false)."""
    cases: list[tuple[str, bool]] = []
    for i in range(1, 26):
        expected = i % 2 == 1
        rhs = i**2 + (i + 2) ** 2 if expected else i**2 + (i + 2) ** 2 + 1
        cases.append((f"{i}^2 + {i + 2}^2 = {rhs}", expected))
    return cases


LINEAR_CASES = _build_linear_cases()
QUADRATIC_CASES = _build_quadratic_cases()
LINEAR_SYSTEM_CASES = _build_linear_system_cases()
NONLINEAR_SYSTEM_CASES = _build_nonlinear_system_cases()
SQUARE_EXPRESSION_CASES = _build_square_expression_cases()
EQUALITY_CASES = _build_equality_check_cases()


def test_total_generated_case_count_is_200() -> None:
    total = (
        len(LINEAR_CASES)
        + len(QUADRATIC_CASES)
        + len(LINEAR_SYSTEM_CASES)
        + len(NONLINEAR_SYSTEM_CASES)
        + len(SQUARE_EXPRESSION_CASES)
        + len(EQUALITY_CASES)
    )
    assert total == 200


@pytest.mark.parametrize("raw_input,expected_x", LINEAR_CASES)
def test_50_linear_equations(raw_input: str, expected_x: int) -> None:
    problem = parse_math_input(raw_input)
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)
    explanation = generate_steps(problem, classification, result)

    assert classification.category == "equation"
    assert result.answer == [expected_x]
    assert explanation.method == "Linear Equation Isolation"
    assert verify_solution(problem, result) is True


@pytest.mark.parametrize("raw_input,expected_roots", QUADRATIC_CASES)
def test_50_quadratic_equations(raw_input: str, expected_roots: set[int]) -> None:
    problem = parse_math_input(raw_input)
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)
    explanation = generate_steps(problem, classification, result)

    assert classification.label == "Quadratic Equation"
    assert set(result.answer) == expected_roots
    assert explanation.steps
    assert verify_solution(problem, result) is True


@pytest.mark.parametrize("raw_input,expected_x,expected_y", LINEAR_SYSTEM_CASES)
def test_25_linear_systems(raw_input: str, expected_x: int, expected_y: int) -> None:
    problem = parse_math_input(raw_input)
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)
    explanation = generate_steps(problem, classification, result)

    x, y = Symbol("x"), Symbol("y")
    assert classification.label == "Linear System of Equations"
    assert result.answer == [{x: expected_x, y: expected_y}]
    assert explanation.steps
    assert verify_solution(problem, result) is True


@pytest.mark.parametrize("raw_input,expected_x,expected_y", NONLINEAR_SYSTEM_CASES)
def test_25_nonlinear_systems(raw_input: str, expected_x: int, expected_y: int) -> None:
    problem = parse_math_input(raw_input)
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)
    explanation = generate_steps(problem, classification, result)

    x, y = Symbol("x"), Symbol("y")
    assert classification.label == "Nonlinear System of Equations"
    assert {x: expected_x, y: expected_y} in result.answer
    assert {x: expected_y, y: expected_x} in result.answer
    assert explanation.steps
    assert verify_solution(problem, result) is True


@pytest.mark.parametrize("raw_input,expected_val", SQUARE_EXPRESSION_CASES)
def test_25_square_expressions(raw_input: str, expected_val: int) -> None:
    problem = parse_math_input(raw_input)
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)

    assert classification.label == "Square / Power Expression"
    assert result.answer == expected_val
    assert verify_solution(problem, result) is True


@pytest.mark.parametrize("raw_input,expected_bool", EQUALITY_CASES)
def test_25_equality_checks(raw_input: str, expected_bool: bool) -> None:
    problem = parse_math_input(raw_input)
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)

    assert classification.category == "equality_check"
    assert result.answer is expected_bool
    assert verify_solution(problem, result) is True
