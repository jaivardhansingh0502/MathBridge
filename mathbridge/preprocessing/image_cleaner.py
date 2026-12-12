"""Clean handwritten math images (grayscale, Dark Mode inversion, crop, and pad)."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class CleanImageResult:
    """Cleaned grayscale image matrix and preprocessing metadata."""

    image: np.ndarray
    output_path: Path | None
    original_size: tuple[int, int]  # (width, height)
    cleaned_size: tuple[int, int]   # (width, height)
    inverted_dark_mode: bool


def _to_grayscale_white_bg(raw: np.ndarray) -> np.ndarray:
    """Convert BGR, BGRA (transparent PNG), or grayscale array to 2D uint8 grayscale."""
    if raw.ndim == 2:
        return raw.astype(np.uint8)
    if raw.shape[2] == 4:
        # Composite transparent Apple Notes / iPad strokes onto a solid white canvas.
        bgr = raw[:, :, :3].astype(np.float32)
        alpha = (raw[:, :, 3:4].astype(np.float32)) / 255.0
        composited = bgr * alpha + 255.0 * (1.0 - alpha)
        return cv2.cvtColor(np.clip(composited, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)


def clean_math_image(
    image_path: str | Path,
    output_path: str | Path | None = None,
    padding: int = 24,
) -> CleanImageResult:
    """Load, normalize, de-noise, crop, and pad a handwritten math image for OCR."""
    src_path = Path(image_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Image file not found: {src_path}")

    # Decode via numpy buffer so non-ASCII Windows paths work reliably with OpenCV.
    raw = cv2.imdecode(np.fromfile(str(src_path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"Could not decode image file: {src_path}")

    orig_h, orig_w = raw.shape[:2]
    gray = _to_grayscale_white_bg(raw)

    # Apple Notes Dark Mode uses light strokes on a dark background; invert so ink is dark.
    inverted_dark_mode = float(np.median(gray)) < 128.0
    if inverted_dark_mode:
        gray = 255 - gray

    # Scale adaptive threshold block size with image dimensions and remove tiny 1-2px dust specks.
    block_size = max(21, min(61, (min(orig_h, orig_w) // 18) | 1))
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    binary = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=block_size,
        C=12,
    )

    fg = (binary < 128).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        if int(areas.max()) >= 40:
            for comp_id in range(1, num_labels):
                if int(stats[comp_id, cv2.CC_STAT_AREA]) <= 9:
                    binary[labels == comp_id] = 255

    ink_ys, ink_xs = np.where(binary < 128)
    if ink_ys.size == 0:
        raise ValueError("Image appears blank — no handwritten math strokes were detected.")

    y_min, y_max = int(ink_ys.min()), int(ink_ys.max()) + 1
    x_min, x_max = int(ink_xs.min()), int(ink_xs.max()) + 1
    cropped = binary[y_min:y_max, x_min:x_max]

    pad = max(0, int(padding))
    cleaned = cv2.copyMakeBorder(
        cropped,
        top=pad,
        bottom=pad,
        left=pad,
        right=pad,
        borderType=cv2.BORDER_CONSTANT,
        value=255,
    )

    saved_path: Path | None = None
    if output_path is not None:
        saved_path = Path(output_path)
        saved_path.parent.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(saved_path.suffix or ".png", cleaned)
        if not ok:
            raise ValueError(f"Failed to encode cleaned image to: {saved_path}")
        encoded.tofile(str(saved_path))

    clean_h, clean_w = cleaned.shape[:2]
    return CleanImageResult(
        image=cleaned,
        output_path=saved_path,
        original_size=(orig_w, orig_h),
        cleaned_size=(clean_w, clean_h),
        inverted_dark_mode=inverted_dark_mode,
    )
