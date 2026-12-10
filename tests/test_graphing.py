"""Tests for 2D function graphing (single/multi-curve, asymptotes, domain gaps, validation)."""

from pathlib import Path

import pytest

from mathbridge.classifier.problem_classifier import classify_problem
from mathbridge.main import solve_text
from mathbridge.parser.expression_parser import parse_math_input
from mathbridge.solver.basic_solver import solve_basic_problem
from mathbridge.verification.verifier import verify_solution


def test_simple_sine_plot_creates_valid_png(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MATHBRIDGE_GRAPH_DIR", str(tmp_path))
    output = solve_text("plot sin(x)")

    assert "Detected : 2D Function Graph" in output
    assert "Verified : True" in output
    png_files = list(tmp_path.glob("*.png"))
    assert len(png_files) == 1
    assert png_files[0].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_quadratic_plot_with_y_equals_and_range(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MATHBRIDGE_GRAPH_DIR", str(tmp_path))
    problem = parse_math_input("graph y = x^2 - 4 from -5 to 5")
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)

    assert result.extra["x_range"] == (-5.0, 5.0)
    curve = result.extra["curves"][0]
    assert curve["y_intercept"] == -4.0
    assert verify_solution(problem, result) is True


def test_multi_curve_plot(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MATHBRIDGE_GRAPH_DIR", str(tmp_path))
    output = solve_text("plot sin(x), cos(x) from -pi to pi")

    assert "Detected : 2D Multi-Curve Graph" in output
    assert "Curve 1:" in output
    assert "Curve 2:" in output
    assert "Verified : True" in output


def test_domain_gaps_and_asymptotes_handled_safely(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MATHBRIDGE_GRAPH_DIR", str(tmp_path))
    for cmd in ("plot sqrt(x) from -5 to 5", "plot 1/x from -4 to 4", "draw tan(x) from -pi to pi"):
        output = solve_text(cmd)
        assert "Verified : True" in output


def test_graph_validation_errors(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MATHBRIDGE_GRAPH_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="less than upper bound"):
        parse_math_input("plot x^2 from 5 to 2")
    with pytest.raises(ValueError, match="single-variable"):
        parse_math_input("plot x + y")
    with pytest.raises(ValueError, match="both bounds"):
        parse_math_input("plot x^2 from 0")


def test_steep_polynomial_auto_frames_roots_without_cutoff(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MATHBRIDGE_GRAPH_DIR", str(tmp_path))
    problem = parse_math_input("plot x^6 - 5x^4 + 4x^2")
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)

    x_min, x_max = result.extra["x_range"]
    assert -3.5 <= x_min <= -2.0
    assert 2.0 <= x_max <= 3.5
    assert result.extra["curves"][0]["points"] == 2400
    assert verify_solution(problem, result) is True

    # Explicit wide range also renders all 2400 points without 150-cap truncation.
    wide_problem = parse_math_input("plot x^6 - 5x^4 + 4x^2 from -5 to 5")
    wide_res = solve_basic_problem(wide_problem, classify_problem(wide_problem))
    assert wide_res.extra["curves"][0]["points"] == 2400
    assert verify_solution(wide_problem, wide_res) is True


POLYNOMIAL_AND_LINEAR_CASES = [
    "plot 5",
    "plot x",
    "plot -3x + 7",
    "plot y = 0.5x - 2",
    "draw y = -2x + 4 from -3 to 6",
    "plot x^2",
    "plot x^2 - 9",
    "plot -x^2 + 6x - 5",
    "plot 2x^2 - 8x + 6",
    "plot x^3",
    "plot x^3 - 3x",
    "plot x^3 - 6x^2 + 11x - 6",
    "plot (x - 1)*(x + 2)*(x - 3)",
    "plot x^4 - 5x^2 + 4",
    "plot x^4 - 16",
    "plot (x^2 - 1)^2",
    "plot x^5 - 5x^3 + 4x",
    "plot x^6 - 5x^4 + 4x^2 from -2.5 to 2.5",
    "plot 0.1*x^4 - x^2 + 2",
    "plot (x - 2)^3 + 1",
]

TRIG_AND_INVERSE_TRIG_CASES = [
    "plot sin(x) from -2*pi to 2*pi",
    "plot cos(x) from -2*pi to 2*pi",
    "plot tan(x) from -1.4 to 1.4",
    "plot tan(x) from -2*pi to 2*pi",
    "plot cot(x) from -pi to pi",
    "plot sec(x) from -pi to pi",
    "plot csc(x) from -pi to pi",
    "plot sin(2x) + cos(3x)",
    "plot sin(x)^2",
    "plot cos(x)^2 from 0 to 2*pi",
    "plot sin(x)*cos(x) from -pi to pi",
    "plot 3*sin(2x - 1) + 1",
    "plot atan(x)",
    "plot asin(x) from -1 to 1",
    "plot acos(x) from -1 to 1",
    "plot sin((x - 2)^(-1))",
    "plot x*sin(1/x) from -1 to 1",
    "plot sin(x)/x from -12 to 12",
]

EXP_LOG_HYPERBOLIC_CASES = [
    "plot e^x from -3 to 3",
    "plot e^(-x) from -3 to 3",
    "plot e^(-x^2) from -4 to 4",
    "plot 2^x from -4 to 4",
    "plot 3^(-x) from -2 to 4",
    "plot ln(x) from 0.1 to 10",
    "plot log(x) from 0.1 to 10",
    "plot ln(x^2 + 1)",
    "plot x*e^(-x) from -1 to 6",
    "plot x^2*e^(-x^2) from -4 to 4",
    "plot x*ln(x) from 0.05 to 5",
    "plot sinh(x) from -3 to 3",
    "plot cosh(x) from -3 to 3",
    "plot tanh(x)",
    "plot 1/(1 + e^(-x))",
    "plot exp(-0.2*x)*cos(4*x) from 0 to 10",
]

RATIONAL_AND_ASYMPTOTE_CASES = [
    "plot 1/x",
    "plot -1/x",
    "plot 1/x^2",
    "plot 1/(x - 2)",
    "plot 1/(x^2 - 1)",
    "plot 1/(x^2 + 1)",
    "plot (x + 1)/(x - 2)",
    "plot x/(x^2 + 1)",
    "plot (x^2 - 1)/(x^2 + 1)",
    "plot 1/(x^2 - 4)",
    "plot (2x + 3)/(x + 1)",
    "plot x^2/(x - 1) from -5 to 5",
    "plot 1/(x*(x - 2)*(x + 2)) from -4 to 4",
    "plot sin(x)/(x^2 + 1)",
]

RADICAL_AND_ABS_CASES = [
    "plot sqrt(x)",
    "plot sqrt(x + 4) from -4 to 8",
    "plot sqrt(x^2 + 1)",
    "plot sqrt(9 - x^2) from -3 to 3",
    "plot -sqrt(16 - x^2) from -4 to 4",
    "plot sqrt(x^2 - 4) from -6 to 6",
    "plot abs(x)",
    "plot abs(x - 2) - 3",
    "plot abs(x^2 - 4)",
    "plot x*abs(x)",
    "plot x^(1/3) from 0 to 8",
    "plot abs(sin(x)) from -2*pi to 2*pi",
]

MULTI_CURVE_CASES = [
    "plot sin(x), cos(x) from -2*pi to 2*pi",
    "plot x, x^2, x^3 from -2 to 2",
    "plot x^2, 2*x + 3 from -3 to 5",
    "plot e^x, ln(x) from 0.1 to 4",
    "plot sin(x), x - x^3/6 from -3 to 3",
    "plot cos(x), 1 - x^2/2 from -3 to 3",
    "plot sqrt(x), x^2 from 0 to 2.5",
    "plot abs(x), x^2 - 2 from -3 to 3",
    "plot sinh(x), cosh(x), tanh(x) from -2.5 to 2.5",
    "plot 1/(x^2 + 1), e^(-x^2) from -4 to 4",
    "plot y = 2x + 1, y = -x + 4 from -4 to 4",
    "plot f(x) = x^3 - 3x, f(x) = x from -2.5 to 2.5",
    "plot sqrt(25 - x^2), -sqrt(25 - x^2) from -5 to 5",
    "plot sin(x), sin(2*x), sin(3*x) from 0 to 2*pi",
]

SYNTAX_AND_VAR_CASES = [
    "graph t^2 - 4*t + 3",
    "draw u^3 - u from -2 to 2",
    "plot f(x) = x^2 - 2*x + 1",
    "graph y = sin(x) + 0.5*cos(2x) from -pi to pi",
    "draw 4*cos(t) - cos(2*t) from 0 to 2*pi",
    "plot (x^2 + 3x + 2)/(x + 2) from -5 to 5",
]

ALL_VALID_GRAPH_CASES = (
    POLYNOMIAL_AND_LINEAR_CASES
    + TRIG_AND_INVERSE_TRIG_CASES
    + EXP_LOG_HYPERBOLIC_CASES
    + RATIONAL_AND_ASYMPTOTE_CASES
    + RADICAL_AND_ABS_CASES
    + MULTI_CURVE_CASES
    + SYNTAX_AND_VAR_CASES
)


@pytest.mark.parametrize("command", ALL_VALID_GRAPH_CASES)
def test_graph_suite_renders_and_verifies(command: str, monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MATHBRIDGE_GRAPH_DIR", str(tmp_path))
    problem = parse_math_input(command)
    classification = classify_problem(problem)
    assert classification.category == "graph"

    result = solve_basic_problem(problem, classification)
    image_path = Path(result.extra["image_path"])
    assert image_path.is_file()
    assert image_path.stat().st_size > 1000
    assert image_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert result.extra["total_points"] > 0
    assert verify_solution(problem, result) is True


@pytest.mark.parametrize(
    ("command", "error_pattern"),
    [
        ("plot sqrt(-x^2 - 1)", "No real finite points"),
        ("plot x^2 from 4 to -4", "less than upper bound"),
        ("plot x^2 from 3 to 3", "less than upper bound"),
        ("plot x + y^2", "single-variable"),
        ("plot x^2 + y^2 = 1", "not general equations"),
        ("plot sin(x) from -pi", "both bounds"),
    ],
)
def test_graph_invalid_inputs_raise_clear_errors(
    command: str, error_pattern: str, monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MATHBRIDGE_GRAPH_DIR", str(tmp_path))
    with pytest.raises(ValueError, match=error_pattern):
        problem = parse_math_input(command)
        classification = classify_problem(problem)
        solve_basic_problem(problem, classification)

