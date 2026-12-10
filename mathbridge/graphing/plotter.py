"""Render clean 2D function graphs to PNG using Matplotlib (Agg backend)."""

import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mathbridge_mpl"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sympy import Expr, Symbol, lambdify

from mathbridge.steps.formatter import format_math


def _sample_expression(expr: Expr, var: Symbol, x_vals: np.ndarray) -> np.ndarray:
    """Evaluate a SymPy expression across x_vals, masking complex values and asymptotes."""
    fn = lambdify(var, expr, modules=["numpy"])
    y_vals = np.full_like(x_vals, np.nan, dtype=float)

    for idx, x_val in enumerate(x_vals):
        try:
            with np.errstate(all="ignore"):
                raw = fn(float(x_val))
            if np.iscomplexobj(raw):
                if abs(np.imag(raw)) > 1e-7:
                    continue
                val = float(np.real(raw))
            else:
                val = float(raw)
            if np.isfinite(val):
                y_vals[idx] = val
        except Exception:
            continue

    # Break lines across large vertical jumps (e.g. tan(x), 1/x asymptotes).
    for idx in range(1, len(y_vals)):
        if np.isfinite(y_vals[idx]) and np.isfinite(y_vals[idx - 1]):
            if abs(y_vals[idx] - y_vals[idx - 1]) > 25.0 or abs(y_vals[idx]) > 150.0:
                y_vals[idx] = np.nan
    return y_vals


def _compute_y_limits(all_y: list[np.ndarray]) -> tuple[float, float]:
    """Choose readable y-axis bounds ignoring extreme asymptote spikes."""
    finite = np.concatenate([y[np.isfinite(y)] for y in all_y if np.any(np.isfinite(y))])
    if finite.size == 0:
        return -10.0, 10.0
    low = float(np.percentile(finite, 2))
    high = float(np.percentile(finite, 98))
    if low == high:
        return low - 2.0, high + 2.0
    pad = 0.12 * (high - low)
    return low - pad, high + pad


def _safe_y_intercept(expr: Expr, var: Symbol, x_min: float, x_max: float) -> float | None:
    """Evaluate f(0) when 0 lies inside [x_min, x_max] and f(0) is finite and real."""
    if not (x_min <= 0.0 <= x_max):
        return None
    try:
        val = expr.subs(var, 0).evalf()
        cval = complex(val)
        if abs(cval.imag) > 1e-7 or not np.isfinite(cval.real):
            return None
        return round(float(cval.real), 4)
    except Exception:
        return None


def plot_expressions(
    expressions: tuple[Expr, ...],
    var: Symbol,
    x_min: float,
    x_max: float,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Plot one or more 1-variable expressions over [x_min, x_max] and save as PNG."""
    if x_min >= x_max:
        raise ValueError(f"Graph lower bound ({x_min}) must be less than upper bound ({x_max}).")

    x_vals = np.linspace(x_min, x_max, 600)
    sampled_curves = [_sample_expression(expr, var, x_vals) for expr in expressions]
    total_points = sum(int(np.sum(np.isfinite(y))) for y in sampled_curves)
    if total_points == 0:
        raise ValueError("No real finite points found in the specified domain to plot.")

    if output_path is None:
        graph_dir = Path(os.environ.get("MATHBRIDGE_GRAPH_DIR", "graphs"))
        graph_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_path = graph_dir / f"plot_{stamp}.png"
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.axhline(0, color="#64748b", linewidth=0.9)
    ax.axvline(0, color="#64748b", linewidth=0.9)
    ax.grid(True, linestyle="--", alpha=0.35)

    summaries: list[dict[str, Any]] = []
    for expr, y_vals in zip(expressions, sampled_curves):
        label = f"{format_math(expr)}"
        ax.plot(x_vals, y_vals, linewidth=2.0, label=label)
        finite = y_vals[np.isfinite(y_vals)]
        summaries.append(
            {
                "expr": expr,
                "label": label,
                "points": int(finite.size),
                "min_y": round(float(np.min(finite)), 4) if finite.size else None,
                "max_y": round(float(np.max(finite)), 4) if finite.size else None,
                "y_intercept": _safe_y_intercept(expr, var, x_min, x_max),
            }
        )

    y_low, y_high = _compute_y_limits(sampled_curves)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_low, y_high)
    ax.set_xlabel(str(var))
    ax.set_ylabel("y")
    title = ",  ".join(f"y = {s['label']}" for s in summaries)
    ax.set_title(title if len(title) <= 65 else f"2D Function Plot ({len(summaries)} curves)")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)

    return {
        "image_path": str(output_path.resolve()),
        "x_range": (x_min, x_max),
        "variable": var,
        "total_points": total_points,
        "curves": summaries,
    }
