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
