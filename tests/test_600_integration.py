"""600 textbook-style integration test cases (RD Sharma / NCERT / Stewart Calculus patterns)."""

import pytest
from sympy import Symbol, integrate, simplify

from mathbridge.classifier.problem_classifier import classify_problem
from mathbridge.parser.expression_parser import parse_math_input
from mathbridge.solver.basic_solver import solve_basic_problem
from mathbridge.steps.step_generator import generate_steps
from mathbridge.verification.verifier import verify_solution


def _f1_algebraic_and_roots() -> list[tuple[str, str]]:
    """50 basic algebraic & fractional power integrals."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 26):
        a, b = (k % 5) + 1, (k % 7) + 2
        cases.append((f"integrate {a}x^{(k % 4) + 1} + {b}x - {k}", "F1-Poly"))
    for k in range(1, 26):
        a = (k % 6) + 1
        cases.append((f"integrate (x^{((k % 3) + 1)} + {a}) / sqrt(x)", "F1-RootDiv"))
    return cases


def _f2_standard_trig() -> list[tuple[str, str]]:
    """50 standard trigonometric integrals including sec^2, cosec^2, sec*tan, cosec*cot."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 51):
        a = (k % 5) + 1
        b = (k % 4) + 1
        mode = k % 5
        if mode == 0:
            cases.append((f"integrate {a}*sin({b}x) + {b}*cos({a}x)", "F2-SinCos"))
        elif mode == 1:
            cases.append((f"integrate {a}*sec({b}x)^2", "F2-Sec2"))
        elif mode == 2:
            cases.append((f"integrate {a}*cosec({b}x)^2", "F2-Cosec2"))
        elif mode == 3:
            cases.append((f"integrate {a}*sec({b}x)*tan({b}x)", "F2-SecTan"))
        else:
            cases.append((f"integrate {a}*cosec({b}x)*cot({b}x)", "F2-CosecCot"))
    return cases


def _f3_exponential_and_reciprocal() -> list[tuple[str, str]]:
    """50 exponential e^(kx), a^x, and 1/(ax + b) integrals."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 26):
        a = (k % 5) + 1
        b = (k % 4) + 2
        cases.append((f"integrate {a}*e^({b}x) + {b}^x", "F3-Exp"))
    for k in range(1, 26):
        a = (k % 4) + 1
        b = (k % 7) + 1
        cases.append((f"integrate {k} / ({a}x + {b})", "F3-LinearRecip"))
    return cases


def _f4_fprime_over_f_substitution() -> list[tuple[str, str]]:
    """50 classic substitution forms: f'(x)/f(x), f'(x)*f(x)^n, tan, cot."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 51):
        a = (k % 5) + 1
        b = (k % 6) + 1
        mode = k % 4
        if mode == 0:
            cases.append((f"integrate (2x + {a}) / (x^2 + {a}x + {b})", "F4-LogSub"))
        elif mode == 1:
            cases.append((f"integrate 2x * (x^2 + {a})^{((k % 4) + 2)}", "F4-PowerSub"))
        elif mode == 2:
            cases.append((f"integrate {a}*tan({b}x)", "F4-Tan"))
        else:
            cases.append((f"integrate {a}*cot({b}x)", "F4-Cot"))
    return cases


def _f5_trig_and_inverse_trig_sub() -> list[tuple[str, str]]:
    """50 composite substitutions with trig, e^(arctan), and ln(x)/x."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 51):
        a = (k % 4) + 1
        n = (k % 4) + 2
        mode = k % 4
        if mode == 0:
            cases.append((f"integrate sin({a}x) * cos({a}x)^{n}", "F5-TrigPowSub"))
        elif mode == 1:
            cases.append((f"integrate sec(x)^2 / (tan(x) + {a})", "F5-SecTanSub"))
        elif mode == 2:
            cases.append((f"integrate {a}*e^(arctan(x)) / (1 + x^2)", "F5-AtanExpSub"))
        else:
            cases.append((f"integrate (ln(x))^{n} / x", "F5-LnSub"))
    return cases


def _f6_special_quadratic_forms() -> list[tuple[str, str]]:
    """50 RD Sharma standard forms: 1/(x^2±a^2), 1/(a^2-x^2), 1/sqrt(a^2±x^2)."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 51):
        a = (k % 8) + 1
        mode = k % 5
        if mode == 0:
            cases.append((f"integrate {k} / (x^2 + {a}^2)", "F6-AtanForm"))
        elif mode == 1:
            cases.append((f"integrate {k} / (x^2 - {a}^2)", "F6-DiffSqForm1"))
        elif mode == 2:
            cases.append((f"integrate {k} / ({a}^2 - x^2)", "F6-DiffSqForm2"))
        elif mode == 3:
            cases.append((f"integrate 1 / sqrt({a}^2 - x^2)", "F6-AsinForm"))
        else:
            cases.append((f"integrate 1 / sqrt(x^2 + {a}^2)", "F6-AsinhForm"))
    return cases


def _f7_integration_by_parts() -> list[tuple[str, str]]:
    """50 integration by parts classics (ILATE/LIATE)."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 51):
        a = (k % 4) + 1
        mode = k % 5
        if mode == 0:
            cases.append((f"integrate x * e^({a}x)", "F7-IBP-Exp"))
        elif mode == 1:
            cases.append((f"integrate x * sin({a}x)", "F7-IBP-Sin"))
        elif mode == 2:
            cases.append((f"integrate x^2 * cos({a}x)", "F7-IBP-Cos2"))
        elif mode == 3:
            cases.append((f"integrate x^{a} * ln(x)", "F7-IBP-Ln"))
        else:
            cases.append((f"integrate arctan({a}x)", "F7-IBP-Atan"))
    return cases


def _f8_exp_cancellation_form() -> list[tuple[str, str]]:
    """50 RD Sharma e^(x)*(f(x) + f'(x)) forms."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 51):
        a = (k % 5) + 1
        n = (k % 4) + 2
        mode = k % 5
        if mode == 0:
            cases.append((f"integrate e^x * ({a}*sin(x) + {a}*cos(x))", "F8-ExpTrig"))
        elif mode == 1:
            cases.append((f"integrate e^x * (x^{n} + {n}*x^{n - 1})", "F8-ExpPoly"))
        elif mode == 2:
            cases.append((f"integrate e^x * ({a}/x - {a}/x^2)", "F8-ExpRecip"))
        elif mode == 3:
            cases.append((f"integrate e^x * (ln(x) + 1/x)", "F8-ExpLn"))
        else:
            cases.append((f"integrate e^({a}x) * ({a}*tan(x) + sec(x)^2)", "F8-ExpTan"))
    return cases


def _f9_partial_fractions() -> list[tuple[str, str]]:
    """50 rational integrals solvable by partial fractions."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 51):
        a = (k % 5) + 1
        b = a + ((k % 4) + 1)
        c = (k % 3) + 1
        if k % 2 == 0:
            cases.append((f"integrate {c} / ((x + {a})*(x + {b}))", "F9-PF-Const"))
        else:
            cases.append((f"integrate ({c}x + {k}) / ((x + {a})*(x + {b}))", "F9-PF-Linear"))
    return cases


def _f10_trig_identities_and_powers() -> list[tuple[str, str]]:
    """50 trigonometric power & product-to-sum integrals."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 51):
        a = (k % 4) + 1
        b = a + ((k % 3) + 1)
        mode = k % 4
        if mode == 0:
            cases.append((f"integrate sin({a}x)^2", "F10-Sin2"))
        elif mode == 1:
            cases.append((f"integrate cos({a}x)^2", "F10-Cos2"))
        elif mode == 2:
            cases.append((f"integrate sin({a}x)*cos({b}x)", "F10-SinCosProd"))
        else:
            cases.append((f"integrate sin({a}x)^3", "F10-Sin3"))
    return cases


def _f11_definite_standard() -> list[tuple[str, str]]:
    """50 definite integrals over polynomials, trig, exp, and rational functions."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 51):
        a = (k % 4) + 1
        b = a + (k % 3) + 1
        mode = k % 4
        if mode == 0:
            cases.append((f"integrate {a}x^2 + {b}x from 0 to {(k % 4) + 1}", "F11-DefPoly"))
        elif mode == 1:
            cases.append((f"integrate sin({a}x) from 0 to pi/{a}", "F11-DefTrig"))
        elif mode == 2:
            cases.append((f"integrate e^({a}x) from 0 to 1", "F11-DefExp"))
        else:
            cases.append((f"integrate 1 / (1 + x^2) from 0 to {a}", "F11-DefAtan"))
    return cases


def _f12_definite_classics() -> list[tuple[str, str]]:
    """50 RD Sharma definite integral classics: sqrt(a^2-x^2), x*e^(-x), sin^2, x/(1+x^2)."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 51):
        a = (k % 5) + 1
        mode = k % 5
        if mode == 0:
            cases.append((f"integrate sqrt({a}^2 - x^2) from 0 to {a}", "F12-CircleArea"))
        elif mode == 1:
            cases.append((f"integrate x * e^(-{a}x) from 0 to 1", "F12-DefIBP"))
        elif mode == 2:
            cases.append((f"integrate sin({a}x)^2 from 0 to pi", "F12-DefSin2"))
        elif mode == 3:
            cases.append((f"integrate x / (x^2 + {a}^2) from 0 to {a}", "F12-DefLogSub"))
        else:
            cases.append((f"integrate cos(x)^2 from 0 to pi/2", "F12-DefCos2HalfPi"))
    return cases


ALL_600_INTEGRATION_CASES = (
    _f1_algebraic_and_roots()
    + _f2_standard_trig()
    + _f3_exponential_and_reciprocal()
    + _f4_fprime_over_f_substitution()
    + _f5_trig_and_inverse_trig_sub()
    + _f6_special_quadratic_forms()
    + _f7_integration_by_parts()
    + _f8_exp_cancellation_form()
    + _f9_partial_fractions()
    + _f10_trig_identities_and_powers()
    + _f11_definite_standard()
    + _f12_definite_classics()
)


def test_integration_suite_has_exactly_600_cases() -> None:
    assert len(ALL_600_INTEGRATION_CASES) == 600


@pytest.mark.parametrize("raw_input,family", ALL_600_INTEGRATION_CASES)
def test_600_textbook_integration_cases(raw_input: str, family: str) -> None:
    problem = parse_math_input(raw_input)
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)
    explanation = generate_steps(problem, classification, result)

    x = Symbol("x")
    assert classification.category == "integral", f"{family}: wrong category"
    assert explanation.steps, f"{family}: missing steps for {raw_input}"

    if problem.limits is None:
        assert result.extra["has_closed_form"] is True, f"{family}: missing closed form for {raw_input}"
        assert verify_solution(problem, result) is True, f"{family}: verification failed for {raw_input}"
    else:
        lower, upper = problem.limits
        expected = simplify(integrate(problem.lhs, (x, lower, upper)))
        assert simplify(result.answer - expected) == 0, f"{family}: wrong definite value for {raw_input}"
        assert verify_solution(problem, result) is True, f"{family}: definite verification failed for {raw_input}"
