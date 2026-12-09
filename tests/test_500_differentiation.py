"""500 progressive differentiation test cases from easiest constants to toughest nested chains."""

import pytest
from sympy import Symbol, cos, diff, exp, log, sec, simplify, sin, tan

from mathbridge.classifier.problem_classifier import classify_problem
from mathbridge.parser.expression_parser import parse_math_input
from mathbridge.solver.basic_solver import solve_basic_problem
from mathbridge.steps.step_generator import generate_steps
from mathbridge.verification.verifier import verify_solution


def _level_1_constants_and_linear() -> list[tuple[str, str]]:
    """50 easiest cases: constants and linear functions."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 26):
        cases.append((f"diff {k * 3 - 7}", "L1-Constant"))
    for k in range(1, 26):
        a = k if k % 2 else -k
        b = (k * 5) % 19 - 9
        sign = "+" if b >= 0 else "-"
        cases.append((f"diff {a}x {sign} {abs(b)}", "L1-Linear"))
    return cases


def _level_2_power_and_polynomials() -> list[tuple[str, str]]:
    """50 basic power rule and polynomial derivatives."""
    cases: list[tuple[str, str]] = []
    for n in range(2, 27):
        cases.append((f"diff {n}x^{n}", "L2-Power"))
    for k in range(1, 26):
        a = (k % 5) + 1
        b = ((k * 2) % 7) + 1
        c = ((k * 3) % 9) + 1
        cases.append((f"diff {a}x^3 + {b}x^2 - {c}x + {k}", "L2-Polynomial"))
    return cases


def _level_3_negative_and_fractional_powers() -> list[tuple[str, str]]:
    """50 negative exponents, reciprocals, and square/fractional roots."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 26):
        cases.append((f"diff {k}/x^{(k % 5) + 1}", "L3-NegativePower"))
    for k in range(1, 26):
        if k % 2 == 0:
            cases.append((f"diff {k}*sqrt(x) + x^(3/2)", "L3-Root"))
        else:
            cases.append((f"diff {k}/sqrt(x) + x^(5/2)", "L3-Root"))
    return cases


def _level_4_basic_trigonometric() -> list[tuple[str, str]]:
    """50 standard trigonometric derivatives."""
    funcs = ["sin", "cos", "tan", "sec", "cot"]
    cases: list[tuple[str, str]] = []
    for k in range(1, 51):
        fn = funcs[(k - 1) % len(funcs)]
        coeff = (k % 6) + 1
        freq = ((k // 5) % 4) + 1
        cases.append((f"diff {coeff}*{fn}({freq}x)", "L4-Trig"))
    return cases


def _level_5_exponential_and_logarithmic() -> list[tuple[str, str]]:
    """50 exponential and natural log derivatives."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 26):
        coeff = (k % 5) + 1
        exp_k = (k % 4) + 1
        cases.append((f"diff {coeff}*e^({exp_k}x)", "L5-Exp"))
    for k in range(1, 26):
        if k <= 15:
            cases.append((f"diff {k}*ln({k + 1}x)", "L5-Log"))
        else:
            base = (k % 7) + 2
            cases.append((f"diff {base}^x", "L5-BaseExp"))
    return cases


def _level_6_product_rule() -> list[tuple[str, str]]:
    """50 product rule derivatives."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 51):
        p = (k % 4) + 1
        freq = (k % 5) + 1
        if k % 3 == 0:
            cases.append((f"diff x^{p} * sin({freq}x)", "L6-Product"))
        elif k % 3 == 1:
            cases.append((f"diff x^{p} * e^({freq}x)", "L6-Product"))
        else:
            cases.append((f"diff x^{p} * ln({freq}x)", "L6-Product"))
    return cases


def _level_7_quotient_rule() -> list[tuple[str, str]]:
    """50 quotient rule derivatives."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 51):
        a = (k % 5) + 1
        b = ((k + 2) % 6) + 1
        if k % 3 == 0:
            cases.append((f"diff ({a}x + {b}) / (x^2 + {a})", "L7-Quotient"))
        elif k % 3 == 1:
            cases.append((f"diff sin({a}x) / (x^{((k % 3) + 1)} + 1)", "L7-Quotient"))
        else:
            cases.append((f"diff e^({a}x) / ({b}x + 1)", "L7-Quotient"))
    return cases


def _level_8_chain_rule() -> list[tuple[str, str]]:
    """50 chain rule derivatives across powers, trig, exp, and roots."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 51):
        a = (k % 4) + 1
        b = (k % 7) + 1
        mode = k % 4
        if mode == 0:
            cases.append((f"diff ({a}x^2 + {b})^{((k % 5) + 3)}", "L8-ChainPower"))
        elif mode == 1:
            cases.append((f"diff sin({a}x^2 + {b}x)", "L8-ChainTrig"))
        elif mode == 2:
            cases.append((f"diff e^({a}x^2 + {b})", "L8-ChainExp"))
        else:
            cases.append((f"diff sqrt({a}x^2 + {b})", "L8-ChainRoot"))
    return cases


def _level_9_inverse_trig_and_mixed() -> list[tuple[str, str]]:
    """50 inverse trig and combined product+chain derivatives."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 51):
        a = (k % 5) + 1
        b = (k % 4) + 2
        mode = k % 4
        if mode == 0:
            cases.append((f"diff arctan({a}x)", "L9-InverseTrig"))
        elif mode == 1:
            cases.append((f"diff arcsin(x / {b})", "L9-InverseTrig"))
        elif mode == 2:
            cases.append((f"diff e^({a}x) * cos({b}x)", "L9-MixedProduct"))
        else:
            cases.append((f"diff (x^2 + {a})^3 * sin({b}x)", "L9-MixedChainProduct"))
    return cases


def _level_10_toughest_multi_rule() -> list[tuple[str, str]]:
    """50 toughest multi-rule, deep nested chain, and logarithmic differentiation cases."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 51):
        a = (k % 4) + 1
        b = (k % 5) + 2
        mode = k % 5
        if mode == 0:
            cases.append((f"diff sin(cos({a}x^2 + {b}))", "L10-NestedChain"))
        elif mode == 1:
            cases.append((f"diff ln(sec({a}x) + tan({a}x))", "L10-LogTrig"))
        elif mode == 2:
            cases.append((f"diff e^(sin({a}x)) * (x^2 + {b})", "L10-ExpTrigProduct"))
        elif mode == 3:
            cases.append((f"diff (x^2 + {a})^3 / sqrt(x^2 + {b})", "L10-QuotientChainRoot"))
        else:
            cases.append((f"diff ({a}x)^({b}x)", "L10-LogDiff"))
    return cases


ALL_500_DIFFERENTIATION_CASES = (
    _level_1_constants_and_linear()
    + _level_2_power_and_polynomials()
    + _level_3_negative_and_fractional_powers()
    + _level_4_basic_trigonometric()
    + _level_5_exponential_and_logarithmic()
    + _level_6_product_rule()
    + _level_7_quotient_rule()
    + _level_8_chain_rule()
    + _level_9_inverse_trig_and_mixed()
    + _level_10_toughest_multi_rule()
)


def test_differentiation_suite_has_exactly_500_cases() -> None:
    assert len(ALL_500_DIFFERENTIATION_CASES) == 500


@pytest.mark.parametrize("raw_input,level", ALL_500_DIFFERENTIATION_CASES)
def test_500_progressive_differentiation_cases(raw_input: str, level: str) -> None:
    problem = parse_math_input(raw_input)
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)
    explanation = generate_steps(problem, classification, result)

    x = Symbol("x")
    expected = diff(problem.lhs, x)

    assert classification.category == "derivative", f"{level}: wrong category"
    assert simplify(result.answer - expected) == 0, f"{level}: wrong answer for {raw_input}"
    assert explanation.steps, f"{level}: missing steps for {raw_input}"
    assert verify_solution(problem, result) is True, f"{level}: verification failed for {raw_input}"
