"""500 progressive double integration test cases across indefinite, rectangular, and variable-bound regions."""

import pytest
from sympy import integrate, simplify

from mathbridge.classifier.problem_classifier import classify_problem
from mathbridge.parser.expression_parser import parse_math_input
from mathbridge.solver.basic_solver import solve_basic_problem
from mathbridge.steps.step_generator import generate_steps
from mathbridge.verification.verifier import verify_solution


def _t1_indef_polynomials() -> list[tuple[str, str]]:
    """50 indefinite polynomial double integrals."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 51):
        a = (k % 5) + 1
        b = ((k * 2) % 6) + 1
        p = (k % 4) + 1
        q = ((k + 1) % 3) + 1
        cases.append((f"double integrate {a}x^{p}*y^{q} + {b}y", "T1-IndefPoly"))
    return cases


def _t2_indef_trig_exp() -> list[tuple[str, str]]:
    """50 indefinite separable trig & exponential double integrals."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 51):
        a = (k % 4) + 1
        b = ((k + 1) % 5) + 1
        if k % 2 == 0:
            cases.append((f"integrate {a}x^2 * sin({b}y) dx dy", "T2-IndefTrig"))
        else:
            cases.append((f"double integrate {a}*e^({b}x + {a}y)", "T2-IndefExp"))
    return cases


def _t3_indef_linear_powers_and_mixed() -> list[tuple[str, str]]:
    """50 indefinite non-separable linear powers and mixed trig-polynomial sums."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 51):
        a = (k % 4) + 1
        b = ((k + 2) % 5) + 1
        if k % 2 == 0:
            n = (k % 3) + 2
            cases.append((f"double integrate ({a}x + {b}y)^{n}", "T3-LinearPower"))
        else:
            cases.append((f"double integrate x^{a}*cos({b}y) + y^{b}*sin({a}x)", "T3-MixedSum"))
    return cases


def _t4_definite_rect_polynomials() -> list[tuple[str, str]]:
    """50 rectangular definite polynomial double integrals."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 51):
        a = (k % 4) + 1
        b = ((k + 1) % 5) + 1
        u1 = (k % 3) + 1
        u2 = ((k + 1) % 3) + 2
        cases.append(
            (
                f"double integrate {a}x^{(k % 3) + 1} + {b}y^2 from x = 0 to {u1}, y = 0 to {u2}",
                "T4-RectPoly",
            )
        )
    return cases


def _t5_definite_rect_trig_exp() -> list[tuple[str, str]]:
    """50 rectangular definite trig & exponential double integrals."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 51):
        a = (k % 4) + 1
        b = ((k + 1) % 4) + 1
        if k % 2 == 0:
            cases.append(
                (
                    f"double integrate sin({a}x)*cos({b}y) from x = 0 to pi/{a}, y = 0 to pi/{2 * b}",
                    "T5-RectTrig",
                )
            )
        else:
            cases.append(
                (
                    f"double integrate e^({a}x + {b}y) from x = 0 to 1, y = 0 to 1",
                    "T5-RectExp",
                )
            )
    return cases


def _t6_triangular_regions() -> list[tuple[str, str]]:
    """50 triangular region double integrals (y = 0..mx and x = 0..my)."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 51):
        m = (k % 4) + 1
        b = (k % 3) + 1
        p = (k % 3) + 1
        if k % 2 == 0:
            cases.append(
                (
                    f"double integrate {m}x^{p}*y from x = 0 to {b}, y = 0 to {m}x",
                    "T6-TriTypeI",
                )
            )
        else:
            cases.append(
                (
                    f"double integrate {m}x*y^{p} from y = 0 to {b}, x = 0 to {m}y",
                    "T6-TriTypeII",
                )
            )
    return cases


def _t7_parabolic_regions() -> list[tuple[str, str]]:
    """50 parabolic region double integrals (y between x^2 and kx)."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 51):
        c = (k % 4) + 1
        a = (k % 3) + 1
        if k % 2 == 0:
            cases.append(
                (
                    f"double integrate {c}x + y from x = 0 to {a}, y = x^2 to {a}x",
                    "T7-BetweenCurves",
                )
            )
        else:
            cases.append(
                (
                    f"double integrate {c}x^2*y from x = 0 to {a}, y = 0 to x^2",
                    "T7-UnderParabola",
                )
            )
    return cases


def _t8_circular_radical_regions() -> list[tuple[str, str]]:
    """50 quarter-circle / radical upper-bound double integrals."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 51):
        r = (k % 5) + 1
        c = ((k + 1) % 4) + 1
        if k % 2 == 0:
            cases.append(
                (
                    f"double integrate {c} from x = 0 to {r}, y = 0 to sqrt({r}^2 - x^2)",
                    "T8-QuarterCircleArea",
                )
            )
        else:
            cases.append(
                (
                    f"double integrate {c}x from x = 0 to {r}, y = 0 to sqrt({r}^2 - x^2)",
                    "T8-QuarterCircleMoment",
                )
            )
    return cases


def _t9_rational_and_substitution() -> list[tuple[str, str]]:
    """50 rational & substitution definite double integrals."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 51):
        a = (k % 5) + 1
        b = ((k + 2) % 5) + 1
        if k % 2 == 0:
            cases.append(
                (
                    f"double integrate x*y / ((x^2 + {a})*(y^2 + {b})) from x = 0 to 1, y = 0 to 1",
                    "T9-RationalSub",
                )
            )
        else:
            cases.append(
                (
                    f"double integrate {a} / ((x + {b})*(y + {a})) from x = 0 to 2, y = 0 to 3",
                    "T9-LogRational",
                )
            )
    return cases


def _t10_auto_ordered_bounds() -> list[tuple[str, str]]:
    """50 order-swapped variable-bound cases verifying automatic inner/outer ordering."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 51):
        a = (k % 4) + 1
        b = (k % 3) + 1
        if k % 2 == 0:
            cases.append(
                (
                    f"double integrate {a}x*y from y = 0 to x^2, x = 0 to {b}",
                    "T10-AutoOrderX",
                )
            )
        else:
            cases.append(
                (
                    f"double integrate {a}x + {b}y from x = 0 to y^2, y = 0 to {b}",
                    "T10-AutoOrderY",
                )
            )
    return cases


ALL_500_DOUBLE_INTEGRAL_CASES = (
    _t1_indef_polynomials()
    + _t2_indef_trig_exp()
    + _t3_indef_linear_powers_and_mixed()
    + _t4_definite_rect_polynomials()
    + _t5_definite_rect_trig_exp()
    + _t6_triangular_regions()
    + _t7_parabolic_regions()
    + _t8_circular_radical_regions()
    + _t9_rational_and_substitution()
    + _t10_auto_ordered_bounds()
)


def test_double_integration_suite_has_exactly_500_cases() -> None:
    assert len(ALL_500_DOUBLE_INTEGRAL_CASES) == 500


@pytest.mark.parametrize("raw_input,tier", ALL_500_DOUBLE_INTEGRAL_CASES)
def test_500_double_integration_cases(raw_input: str, tier: str) -> None:
    problem = parse_math_input(raw_input)
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)
    explanation = generate_steps(problem, classification, result)

    assert classification.category == "double_integral", f"{tier}: wrong category"
    assert explanation.steps, f"{tier}: missing steps for {raw_input}"
    assert result.extra["has_closed_form"] is True, f"{tier}: missing closed form for {raw_input}"

    if result.extra["inner_limits"] is not None:
        inner_var = result.extra["inner_var"]
        outer_var = result.extra["outer_var"]
        l1, u1 = result.extra["inner_limits"]
        l2, u2 = result.extra["outer_limits"]
        expected = simplify(integrate(problem.lhs, (inner_var, l1, u1), (outer_var, l2, u2)))
        assert simplify(result.answer - expected) == 0, f"{tier}: wrong definite value for {raw_input}"

    assert verify_solution(problem, result) is True, f"{tier}: verification failed for {raw_input}"
