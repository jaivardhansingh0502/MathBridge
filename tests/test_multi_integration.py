"""Tests for triple integration and general N-fold multiple integration."""

import pytest
from sympy import Symbol, cos, pi, simplify

from mathbridge.classifier.problem_classifier import classify_problem
from mathbridge.main import solve_text
from mathbridge.parser.expression_parser import parse_math_input
from mathbridge.solver.basic_solver import solve_basic_problem
from mathbridge.steps.step_generator import generate_steps
from mathbridge.verification.verifier import verify_solution


def _solve_multi(raw: str):
    problem = parse_math_input(raw)
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)
    explanation = generate_steps(problem, classification, result)
    verified = verify_solution(problem, result)
    return problem, classification, result, explanation, verified


def test_indefinite_triple_integral() -> None:
    x, y, z = Symbol("x"), Symbol("y"), Symbol("z")
    _, cls, res, exp_steps, ok = _solve_multi("triple integrate x*y*z")
    assert cls.category == "multi_integral"
    assert cls.label == "Indefinite Triple Integration"
    assert simplify(res.answer - (x**2 * y**2 * z**2) / 8) == 0
    assert exp_steps.method == "Iterated Indefinite Triple Integration"
    assert ok is True


def test_indefinite_triple_integral_dx_dy_dz_syntax() -> None:
    x, y, z = Symbol("x"), Symbol("y"), Symbol("z")
    _, cls, res, _, ok = _solve_multi("integrate x*y*sin(z) dx dy dz")
    assert cls.label == "Indefinite Triple Integration"
    assert simplify(res.answer - (-x**2 * y**2 * cos(z) / 4)) == 0
    assert ok is True


def test_definite_triple_integral_box() -> None:
    _, cls, res, exp_steps, ok = _solve_multi(
        "triple integrate x + y + z from x = 0 to 1, y = 0 to 2, z = 0 to 3"
    )
    assert cls.label == "Definite Triple Integration"
    assert res.answer == 18
    assert exp_steps.method == "Iterated Definite Triple Integration"
    assert ok is True


def test_tetrahedral_triple_integral_auto_ordered() -> None:
    _, _, res1, _, ok1 = _solve_multi(
        "triple integrate x*y*z from x = 0 to 1, y = 0 to 1 - x, z = 0 to 1 - x - y"
    )
    _, _, res2, _, ok2 = _solve_multi(
        "triple integrate x*y*z from z = 0 to 1 - x - y, y = 0 to 1 - x, x = 0 to 1"
    )
    assert res1.answer == res2.answer
    assert str(res1.answer) == "1/720"
    assert ok1 is True and ok2 is True


def test_cylindrical_like_triple_integral_paraboloid_volume() -> None:
    _, _, res, _, ok = _solve_multi(
        "triple integrate 1 from x = -1 to 1, y = -sqrt(1 - x^2) to sqrt(1 - x^2), z = 0 to 1 - x^2 - y^2"
    )
    assert simplify(res.answer - pi / 2) == 0
    assert ok is True


def test_quadruple_4d_indefinite_and_definite() -> None:
    x, y, z, w = Symbol("x"), Symbol("y"), Symbol("z"), Symbol("w")
    _, cls_indef, res_indef, exp_indef, ok_indef = _solve_multi("quadruple integrate x*y*z*w")
    assert cls_indef.label == "Indefinite Quadruple Integration"
    assert simplify(res_indef.answer - (x**2 * y**2 * z**2 * w**2) / 16) == 0
    assert ok_indef is True
    assert "Quadruple" in exp_indef.method

    _, cls_def, res_def, _, ok_def = _solve_multi(
        "integrate x*y*z*w from x = 0 to 1, y = 0 to 1, z = 0 to 1, w = 0 to 1"
    )
    assert cls_def.label == "Definite Quadruple Integration"
    assert str(res_def.answer) == "1/16"
    assert ok_def is True


def test_5d_multiple_integral() -> None:
    _, cls, res, exp_steps, ok = _solve_multi(
        "multiple integrate 1 from a = 0 to 1, b = 0 to 2, c = 0 to 3, d = 0 to 1, t = 0 to 2"
    )
    assert cls.label == "Definite 5-Fold Integration"
    assert res.answer == 12
    assert "5-Fold" in exp_steps.method
    assert ok is True


def test_triple_integral_cli_output() -> None:
    output = solve_text("triple integrate x*y*z from x = 0 to 1, y = 0 to 1 - x, z = 0 to 1 - x - y")
    assert "Detected : Definite Triple Integration" in output
    assert "1 / 720" in output
    assert "Verified : True" in output


def test_circular_3d_bounds_rejected() -> None:
    with pytest.raises(ValueError, match="circularly"):
        problem = parse_math_input("triple integrate 1 from x = 0 to y, y = 0 to z, z = 0 to x")
        solve_basic_problem(problem, classify_problem(problem))
