"""Tests for OpenCV handwritten math image preprocessing."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from mathbridge.preprocessing import CleanImageResult, clean_math_image


def _draw_sample_equation(
    path: Path,
    bg_color: tuple[int, ...],
    ink_color: tuple[int, ...],
    mode: str = "RGB",
) -> None:
    img = Image.new(mode, (420, 180), color=bg_color)
    draw = ImageDraw.Draw(img)
    # Draw crisp mock strokes resembling "x^2 + 1 = 0" inside wide empty margins.
    draw.line([(90, 75), (120, 105)], fill=ink_color, width=5)
    draw.line([(120, 75), (90, 105)], fill=ink_color, width=5)
    draw.line([(170, 90), (200, 90)], fill=ink_color, width=5)
    draw.line([(185, 75), (185, 105)], fill=ink_color, width=5)
    draw.line([(245, 75), (245, 105)], fill=ink_color, width=5)
    draw.line([(280, 84), (310, 84)], fill=ink_color, width=5)
    draw.line([(280, 96), (310, 96)], fill=ink_color, width=5)
    img.save(path)


def test_clean_light_mode_image_trims_and_pads(tmp_path: Path) -> None:
    raw_path = tmp_path / "light.png"
    out_path = tmp_path / "light_clean.png"
    _draw_sample_equation(raw_path, bg_color=(245, 245, 245), ink_color=(25, 25, 25))

    result = clean_math_image(raw_path, output_path=out_path, padding=16)
    assert isinstance(result, CleanImageResult)
    assert result.inverted_dark_mode is False
    assert result.original_size == (420, 180)
    assert result.cleaned_size[0] < result.original_size[0]
    assert result.cleaned_size[1] < result.original_size[1]
    assert out_path.is_file()
    assert out_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    # Border padding pixels must be pure white (255), with dark ink inside.
    assert int(result.image[0, 0]) == 255
    assert int(result.image.min()) == 0


def test_clean_dark_mode_image_auto_inverts_to_dark_on_white(tmp_path: Path) -> None:
    dark_path = tmp_path / "dark_notes.png"
    out_path = tmp_path / "dark_clean.png"
    _draw_sample_equation(dark_path, bg_color=(20, 20, 22), ink_color=(240, 240, 240))

    result = clean_math_image(dark_path, output_path=out_path, padding=16)
    assert result.inverted_dark_mode is True
    assert float(np.median(result.image)) == 255.0
    assert int(result.image.min()) == 0
    assert out_path.is_file()


def test_clean_transparent_rgba_png_composites_onto_white(tmp_path: Path) -> None:
    rgba_path = tmp_path / "transparent.png"
    _draw_sample_equation(rgba_path, bg_color=(255, 255, 255, 0), ink_color=(15, 15, 15, 255), mode="RGBA")

    result = clean_math_image(rgba_path, padding=12)
    assert result.inverted_dark_mode is False
    assert float(np.median(result.image)) == 255.0
    assert int(result.image.min()) == 0


def test_clean_blank_or_missing_image_raises_errors(tmp_path: Path) -> None:
    blank_path = tmp_path / "blank.png"
    Image.new("RGB", (200, 100), color=(255, 255, 255)).save(blank_path)

    with pytest.raises(FileNotFoundError):
        clean_math_image(tmp_path / "does_not_exist.png")
    with pytest.raises(ValueError, match="blank"):
        clean_math_image(blank_path)


def test_clean_ignores_isolated_corner_dust_dots_when_cropping(tmp_path: Path) -> None:
    noisy_path = tmp_path / "noisy_highres.png"
    img = Image.new("RGB", (1200, 600), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.line([(500, 280), (650, 280)], fill=(0, 0, 0), width=4)
    draw.point([(10, 10), (1180, 580)], fill=(0, 0, 0))
    img.save(noisy_path)

    result = clean_math_image(noisy_path, padding=16)
    assert result.cleaned_size[0] < 300
    assert result.cleaned_size[1] < 100

