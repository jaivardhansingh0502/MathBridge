"""200 progressive partial differentiation test cases from basic polynomials to mixed 3D partials."""

import pytest
from sympy import diff, simplify

from mathbridge.classifier.problem_classifier import classify_problem
from mathbridge.parser.expression_parser import parse_math_input
from mathbridge.solver.basic_solver import solve_basic_problem
from mathbridge.steps.step_generator import generate_steps
from mathbridge.verification.verifier import verify_solution


def _tier_1_polynomials() -> list[tuple[str, str]]:
    """40 basic 2-variable polynomial partial derivatives (wrt x and wrt y)."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 21):
        a = (k % 5) + 1
        b = ((k * 2) % 6) + 1
        p = (k % 4) + 1
        q = ((k + 1) % 3) + 1
        expr = f"{a}x^{p}*y^{q} + {b}y^3 - {k}x"
        cases.append((f"partial {expr} wrt x", "T1-PolyX"))
        cases.append((f"partial {expr} wrt y", "T1-PolyY"))
    return cases


def _tier_2_gradients() -> list[tuple[str, str]]:
    """40 multi-variable functions without wrt (computes full gradient)."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 21):
        a = (k % 4) + 1
        b = ((k + 1) % 5) + 1
        cases.append((f"partial {a}x^2*y + {b}x*y^2 + {k}", "T2-Grad2D"))
    for k in range(1, 21):
        a = (k % 3) + 1
        b = ((k + 2) % 4) + 1
        cases.append((f"partial {a}x^2*y*z + {b}y*z^2 + {k}x*z", "T2-Grad3D"))
    return cases


def _tier_3_trig_exp_log() -> list[tuple[str, str]]:
    """40 trigonometric, exponential, and logarithmic partial derivatives."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 21):
        a = (k % 4) + 1
        b = ((k + 1) % 5) + 1
        cases.append((f"del/del x sin({a}xy) + {b}*e^({a}x + {b}y)", "T3-TrigExp"))
        cases.append((f"∂/∂y ln({a}x + {b}y) + x*cos({a}y)", "T3-LogTrig"))
    return cases


def _tier_4_quotient_and_chain() -> list[tuple[str, str]]:
    """40 chain, product, and quotient rule partial derivatives."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 21):
        a = (k % 4) + 1
        b = ((k + 2) % 5) + 1
        p = (k % 3) + 2
        if k % 2 == 0:
            cases.append((f"partial ({a}x + {b}y)^{p} wrt x", "T4-ChainPoly"))
            cases.append((f"partial (x^{a} * y^{b}) / (x + y) wrt y", "T4-Quotient"))
        else:
            cases.append((f"partial sqrt({a}x^2 + {b}y^2) wrt x", "T4-ChainRoot"))
            cases.append((f"partial e^(x^2 + {a}y^2) * sin({b}xy) wrt y", "T4-ExpTrigChain"))
    return cases


def _tier_5_mixed_and_higher_order() -> list[tuple[str, str]]:
    """40 mixed 2nd-order and 3rd-order partial derivatives."""
    cases: list[tuple[str, str]] = []
    for k in range(1, 21):
        a = (k % 4) + 1
        b = ((k + 1) % 5) + 1
        if k % 2 == 0:
            cases.append((f"partial {a}x^3*y^2 + sin({b}xy) wrt x, y", "T5-MixedXY"))
            cases.append((f"partial {a}x^3*y^2 + sin({b}xy) wrt y, x", "T5-MixedYX"))
        else:
            cases.append((f"partial {a}x^4*y + {b}e^(xy) wrt x, x", "T5-SecondXX"))
            cases.append((f"partial {a}x^2*y^2*z^2 + x*y*z wrt x, y, z", "T5-ThirdXYZ"))
    return cases


ALL_200_PARTIAL_CASES = (
    _tier_1_polynomials()
    + _tier_2_gradients()
    + _tier_3_trig_exp_log()
    + _tier_4_quotient_and_chain()
    + _tier_5_mixed_and_higher_order()
)


def test_partial_suite_has_exactly_200_cases() -> None:
    assert len(ALL_200_PARTIAL_CASES) == 200


@pytest.mark.parametrize("raw_input,tier", ALL_200_PARTIAL_CASES)
def test_200_partial_differentiation_cases(raw_input: str, tier: str) -> None:
    problem = parse_math_input(raw_input)
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)
    explanation = generate_steps(problem, classification, result)

    assert classification.category == "partial_derivative", f"{tier}: wrong category"
    assert explanation.steps, f"{tier}: missing steps for {raw_input}"

    mode = result.extra["mode"]
    if mode == "single":
        var = result.extra["variable"]
        expected = diff(problem.lhs, var)
        assert simplify(result.answer - expected) == 0, f"{tier}: wrong answer"
    elif mode == "mixed":
        expected = diff(problem.lhs, *result.extra["wrt_vars"])
        assert simplify(result.answer - expected) == 0, f"{tier}: wrong mixed answer"
    else:
        for var in problem.variables:
            expected = diff(problem.lhs, var)
            assert simplify(result.answer[var] - expected) == 0, f"{tier}: wrong gradient for {var}"

    assert verify_solution(problem, result) is True, f"{tier}: verification failed for {raw_input}"
