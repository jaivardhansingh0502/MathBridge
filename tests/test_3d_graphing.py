"""Tests for 3D surface plotting ('plot3d', 'graph3d', 'draw3d', 'plot z = ...')."""

from pathlib import Path

import pytest

from mathbridge.main import solve_text


@pytest.mark.parametrize(
    "command",
    [
        "plot3d sin(x)*cos(y) from -pi to pi",
        "plot3d x^2 - y^2",
        "plot3d x^2 + y^2 from x = -3 to 3, y = -3 to 3",
        "graph3d exp(-(x^2 + y^2)) from -2.5 to 2.5",
        "draw3d sin(sqrt(x^2 + y^2)) from -8 to 8",
        "plot z = sqrt(25 - x^2 - y^2) from -5 to 5",
        "plot3d cos(x) + sin(y) from -pi to pi",
        "plot3d 1/(x^2 + y^2 + 0.5)",
        "plot3d x*y*exp(-(x^2 + y^2)) from -2.5 to 2.5",
        "plot3d x^3 - 3*x*y^2 from -2 to 2",
        "plot3d sin(x)*cos(y), 0.5 from -pi to pi",
        "plot3d 4",
    ],
)
def test_3d_surface_plots_create_valid_png(command: str, monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MATHBRIDGE_GRAPH_DIR", str(tmp_path))
    output = solve_text(command)

    assert "Detected : 3D" in output
    assert "Verified : True" in output
    png_files = list(tmp_path.glob("*.png"))
    assert len(png_files) == 1
    assert png_files[0].stat().st_size > 2000
    assert png_files[0].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize(
    ("command", "error_pattern"),
    [
        ("plot3d x + y + z", "at most two variables"),
        ("plot3d sqrt(-x^2 - y^2 - 1)", "No real finite points"),
        ("plot3d x^2 + y^2 from 4 to -4", "less than upper bound"),
        ("plot3d x^2 + y^2 from x = 3 to 3, y = -2 to 2", "less than upper bound"),
    ],
)
def test_3d_surface_validation_errors(
    command: str, error_pattern: str, monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MATHBRIDGE_GRAPH_DIR", str(tmp_path))
    with pytest.raises(ValueError, match=error_pattern):
        solve_text(command)
