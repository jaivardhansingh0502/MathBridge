"""Tests for automatic curve, surface, and volume PNG plots when solving 1D/2D/3D integrals."""

from pathlib import Path

import pytest

from mathbridge.main import solve_text


@pytest.mark.parametrize(
    "command",
    [
        "integrate sin(x) from 0 to pi",
        "integrate x^3 - x from -1 to 1",
        "integrate x*cos(x)",
        "integrate e^(-x^2)",
        "double integrate x*y from x = 0 to sqrt(1 - y^2), y = 0 to 1",
        "double integrate x^2 + y^2",
        "triple integrate x*y*z from x = 0 to 1, y = 0 to 1 - x, z = 0 to 1 - x - y",
        "triple integrate x + y + z",
    ],
)
def test_solve_text_integrals_auto_generate_valid_png(
    command: str, monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MATHBRIDGE_GRAPH_DIR", str(tmp_path))
    monkeypatch.setenv("MATHBRIDGE_AUTO_PLOT", "1")
    output = solve_text(command)

    assert "Verified : True" in output
    assert "Plot     : " in output
    png_files = list(tmp_path.glob("*.png"))
    assert len(png_files) == 1
    assert png_files[0].stat().st_size > 1000
    assert png_files[0].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_symbolic_parameter_integral_skips_plot_safely(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MATHBRIDGE_GRAPH_DIR", str(tmp_path))
    output = solve_text("integrate a*x wrt x")

    assert "Verified : True" in output
    assert "Plot     : " not in output
    assert list(tmp_path.glob("*.png")) == []
