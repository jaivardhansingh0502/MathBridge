"""Tests for translating OCR LaTeX strings into solvable MathBridge commands."""

import pytest
from sympy import simplify, sympify

from mathbridge.classifier.problem_classifier import classify_problem
from mathbridge.main import solve_text
from mathbridge.parser.expression_parser import parse_math_input
from mathbridge.recognition import latex_to_mathbridge
from mathbridge.solver.basic_solver import solve_basic_problem
from mathbridge.verification.verifier import verify_solution


@pytest.mark.parametrize(
    ("latex_input", "expected_answer"),
    [
        (r"x^{2} + 5x + 6 = 0", None),  # Checked via verified solver output
        (r"\frac{x^{2} - 1}{x - 1}", "x + 1"),
        (r"\sqrt{16} + 3^{2}", "13"),
        (r"\sqrt[3]{27}", "3"),
        (r"\left(x + 2\right)^{2}", "(x + 2)**2"),
        (r"\int x \cos(x) \, dx", "x*sin(x) + cos(x)"),
        (r"\int_{0}^{\pi} \sin(x) \, dx", "2"),
        (r"\int_{0}^{2} x^{2} \, dx", "8/3"),
        (r"\iint x y \, dx \, dy", "x**2*y**2/4"),
        (r"\int_{0}^{1} \int_{0}^{y} x y \, dx \, dy", "1/8"),
        (r"\int_{0}^{1} \int_{0}^{1-x} \int_{0}^{1-x-y} x y z \, dz \, dy \, dx", "1/720"),
        (r"\frac{d}{dx} \left( x^{3} \sin(x) \right)", "x**2*(x*cos(x) + 3*sin(x))"),
        (r"\frac{\partial}{\partial x} (x^{2} y + y^{3})", "2*x*y"),
        (r"\frac{\partial^{2}}{\partial x \partial y} (x^{2} y)", "2*x"),
        (r"\frac{\partial^{2}}{\partial x^{2}} (x^{3} y)", "6*x*y"),
        (r"\lim_{x \to 0} \frac{\sin(x)}{x}", "1"),
        (r"\lim_{x \to 0^{+}} \frac{1}{x}", "oo"),
        (r"$\det \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}$", "-2"),
        (r"\begin{vmatrix} 5 & 2 \\ 1 & 4 \end{vmatrix}", "18"),
        (r"y'' + y = 0, y(0) = 1, y'(0) = 0", None),
        (r"\frac{dy}{dx} + 2y = 0, y(0) = 3", None),
        (r"\frac{d^{2}y}{dx^{2}} + y = 0", None),
        (r"\frac{d^{2}}{dx^{2}}(x^{4})", "12*x**2"),
        (r"\log_{2}(8)", "3"),
        (r"\log_{10}(x)", "log(x)/log(10)"),
        (r"|x - 2| = 3", None),
    ],
)
def test_latex_translator_end_to_end_solves_and_verifies(
    latex_input: str, expected_answer: str | None
) -> None:
    command = latex_to_mathbridge(latex_input)
    problem = parse_math_input(command)
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)

    assert verify_solution(problem, result) is True
    if expected_answer is not None:
        if expected_answer == "oo":
            from sympy import oo

            assert result.answer == oo
        else:
            assert simplify(result.answer - sympify(expected_answer)) == 0


def test_latex_matrix_and_cli_integration(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("MATHBRIDGE_GRAPH_DIR", str(tmp_path))
    monkeypatch.setenv("MATHBRIDGE_AUTO_PLOT", "0")

    cmd = latex_to_mathbridge(r"\int_{0}^{\pi} \sin(x) \, dx")
    assert cmd == "integrate sin(x) from 0 to pi wrt x"
    assert "Verified : True" in solve_text(cmd)


@pytest.mark.parametrize(
    "bad_latex",
    [
        "",
        "   ",
        "$$   $$",
        r"\frac{1}{2",
        r"\sqrt[3{x}",
        r"\unknownfoo{x}",
    ],
)
def test_invalid_or_empty_latex_raises_value_error(bad_latex: str) -> None:
    with pytest.raises(ValueError):
        latex_to_mathbridge(bad_latex)
