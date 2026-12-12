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


def test_spherical_octant_volume_solves_numerically_without_hanging() -> None:
    import math

    problem = parse_math_input(
        "triple integrate 1 from x = 0 to 1, y = 0 to sqrt(1 - x^2), z = 0 to sqrt(1 - x^2 - y^2)"
    )
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)
    assert abs(float(result.answer) - math.pi / 6.0) < 1e-4
    assert verify_solution(problem, result) is True



def _m1_indefinite_3d_and_4d() -> list[tuple[str, str]]:
    """40 indefinite 3D and 4D multiple integrals."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 41):
        a = (k % 4) + 1
        b = ((k + 1) % 3) + 1
        mode = k % 4
        if mode == 0:
            cases.append((f"triple integrate {a}x^{b}*y*z^{((k % 3) + 1)}", "Indefinite Triple Integration"))
        elif mode == 1:
            cases.append((f"integrate {a}x*sin({b}y)*cos(z) dx dy dz", "Indefinite Triple Integration"))
        elif mode == 2:
            cases.append((f"triple integrate e^({a}x + {b}y + z)", "Indefinite Triple Integration"))
        else:
            cases.append((f"quadruple integrate {a}x^{b}*y*z*w", "Indefinite Quadruple Integration"))
    return cases


def _m2_3d_rectangular_boxes() -> list[tuple[str, str]]:
    """40 definite 3D box integrals over polynomials, trig, and exponentials."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 41):
        a = (k % 4) + 1
        b = ((k + 1) % 3) + 1
        c = ((k + 2) % 3) + 1
        if k % 2 == 0:
            cases.append(
                (
                    f"triple integrate {a}x^2 + {b}y + {c}z from x = 0 to {b}, y = 0 to {c}, z = 0 to {a}",
                    "Definite Triple Integration",
                )
            )
        else:
            cases.append(
                (
                    f"triple integrate sin({a}x)*cos({b}y)*e^(z) from x = 0 to pi/{a}, y = 0 to pi/{2 * b}, z = 0 to 1",
                    "Definite Triple Integration",
                )
            )
    return cases


def _m3_tetrahedral_and_wedge_regions() -> list[tuple[str, str]]:
    """40 definite 3D integrals over tetrahedral and wedge variable-bound regions."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 41):
        a = (k % 3) + 1
        c = (k % 5) + 1
        if k % 2 == 0:
            cases.append(
                (
                    f"triple integrate {c}x*y*z from x = 0 to {a}, y = 0 to {a} - x, z = 0 to {a} - x - y",
                    "Definite Triple Integration",
                )
            )
        else:
            cases.append(
                (
                    f"triple integrate {c}x + y*z from x = 0 to {a}, y = 0 to {a}*x, z = 0 to x + y",
                    "Definite Triple Integration",
                )
            )
    return cases


def _m4_paraboloid_and_curved_regions() -> list[tuple[str, str]]:
    """40 definite 3D integrals over curved radical & parabolic boundaries."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 41):
        r = (k % 3) + 1
        c = ((k + 1) % 4) + 1
        if k % 2 == 0:
            cases.append(
                (
                    f"triple integrate {c} from x = -{r} to {r}, y = -sqrt({r}^2 - x^2) to sqrt({r}^2 - x^2), z = 0 to {r}^2 - x^2 - y^2",
                    "Definite Triple Integration",
                )
            )
        else:
            cases.append(
                (
                    f"triple integrate {c}*z from x = 0 to {r}, y = 0 to {r}, z = 0 to x*y",
                    "Definite Triple Integration",
                )
            )
    return cases


def _m5_4d_5d_and_auto_reordered() -> list[tuple[str, str]]:
    """40 quadruple, 5-fold, and reversed-order auto-sorted 3D/4D integrals."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 41):
        a = (k % 4) + 1
        b = ((k + 1) % 3) + 1
        mode = k % 4
        if mode == 0:
            cases.append(
                (
                    f"quadruple integrate {a}x*y*z*w from x = 0 to 1, y = 0 to {b}, z = 0 to 1, w = 0 to 2",
                    "Definite Quadruple Integration",
                )
            )
        elif mode == 1:
            cases.append(
                (
                    f"quadruple integrate {a} from x = 0 to 1, y = 0 to 1 - x, z = 0 to 1 - x - y, w = 0 to 1 - x - y - z",
                    "Definite Quadruple Integration",
                )
            )
        elif mode == 2:
            cases.append(
                (
                    f"multiple integrate {a}*x + {b} from x = 0 to 1, y = 0 to 2, z = 0 to 1, u = 0 to 2, v = 0 to 1",
                    "Definite 5-Fold Integration",
                )
            )
        else:
            cases.append(
                (
                    f"triple integrate {a}x*y from z = 0 to {b} - x - y, y = 0 to {b} - x, x = 0 to {b}",
                    "Definite Triple Integration",
                )
            )
    return cases


ALL_200_MULTI_CASES = (
    _m1_indefinite_3d_and_4d()
    + _m2_3d_rectangular_boxes()
    + _m3_tetrahedral_and_wedge_regions()
    + _m4_paraboloid_and_curved_regions()
    + _m5_4d_5d_and_auto_reordered()
)


def test_multi_integration_suite_has_200_extra_cases() -> None:
    assert len(ALL_200_MULTI_CASES) == 200


@pytest.mark.parametrize("raw_input,expected_label", ALL_200_MULTI_CASES)
def test_200_triple_and_multi_integration_cases(raw_input: str, expected_label: str) -> None:
    _, cls, res, exp_steps, ok = _solve_multi(raw_input)
    assert cls.label == expected_label
    assert res.extra["has_closed_form"] is True
    assert exp_steps.steps
    assert ok is True
