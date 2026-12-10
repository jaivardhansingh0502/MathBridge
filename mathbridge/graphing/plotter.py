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
from sympy import Expr, Poly, Symbol, diff, lambdify, real_roots

from mathbridge.steps.formatter import format_math


def _polynomial_features(expr: Expr, var: Symbol) -> tuple[list[float], list[float]]:
    """Return real root x-values and local extremum y-values for polynomials (deg >= 2)."""
    try:
        poly = Poly(expr, var)
        if poly.degree() < 2:
            return [], []
        roots_x = [float(r.evalf()) for r in real_roots(poly)]
        crit_poly = Poly(diff(expr, var), var)
        crit_x = [float(r.evalf()) for r in real_roots(crit_poly)]
        crit_y = [float(expr.subs(var, cx).evalf()) for cx in crit_x]
        return roots_x + crit_x, crit_y
    except Exception:
        return [], []


def _auto_x_range(
    expressions: tuple[Expr, ...],
    var: Symbol,
    default_min: float,
    default_max: float,
) -> tuple[float, float, list[float]]:
    """Choose a readable x-range centered on polynomial roots/extrema when bounds aren't explicit."""
    all_x: list[float] = []
    all_crit_y: list[float] = []
    for expr in expressions:
        xs, ys = _polynomial_features(expr, var)
        all_x.extend(xs)
        all_crit_y.extend(ys)

    if not all_x:
        return default_min, default_max, []

    lo, hi = min(all_x), max(all_x)
    span = max(hi - lo, 2.0)
    pad = max(0.5, 0.18 * span)
    return round(lo - pad, 3), round(hi + pad, 3), all_crit_y


def _sample_expression(expr: Expr, var: Symbol, x_vals: np.ndarray) -> np.ndarray:
    """Evaluate a SymPy expression across x_vals, masking complex values and true asymptotes."""
    fn = lambdify(var, expr, modules=["numpy"])
    raw_y = np.full_like(x_vals, np.nan, dtype=float)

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
            if np.isfinite(val) and abs(val) < 1e8:
                raw_y[idx] = val
        except Exception:
            continue

    plot_y = raw_y.copy()
    finite = raw_y[np.isfinite(raw_y)]
    if finite.size == 0:
        return plot_y

    scale = max(1.0, float(np.percentile(np.abs(finite), 85)))
    jump_threshold = max(20.0, 4.0 * scale)

    # Break lines only at true vertical asymptote sign flips (never truncate smooth steep curves).
    for idx in range(1, len(raw_y)):
        y_prev, y_curr = raw_y[idx - 1], raw_y[idx]
        if np.isfinite(y_prev) and np.isfinite(y_curr):
            if y_prev * y_curr < 0 and abs(y_curr - y_prev) > jump_threshold:
                plot_y[idx] = np.nan
    return plot_y


def _compute_y_limits(
    all_y: list[np.ndarray],
    crit_y: list[float],
) -> tuple[float, float]:
    """Choose readable y-axis bounds so interior bumps aren't squashed by asymptotes or steep tails."""
    finite = np.concatenate([y[np.isfinite(y)] for y in all_y if np.any(np.isfinite(y))])
    if finite.size == 0:
        return -10.0, 10.0

    y_min_all, y_max_all = float(np.min(finite)), float(np.max(finite))

    # If polynomial extrema are much smaller than tail blowup, frame around the extrema cleanly.
    if crit_y:
        c_low, c_high = min(crit_y + [0.0]), max(crit_y + [0.0])
        c_span = max(c_high - c_low, 2.0)
        if (y_max_all - y_min_all) > 10.0 * c_span:
            return c_low - 0.5 * c_span, c_high + 1.5 * c_span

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
    bounds_explicit: bool = False,
) -> dict[str, Any]:
    """Plot one or more 1-variable expressions over [x_min, x_max] and save as PNG."""
    if x_min >= x_max:
        raise ValueError(f"Graph lower bound ({x_min}) must be less than upper bound ({x_max}).")

    crit_y: list[float] = []
    if not bounds_explicit:
        x_min, x_max, crit_y = _auto_x_range(expressions, var, x_min, x_max)

    x_vals = np.linspace(x_min, x_max, 2400)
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

    y_low, y_high = _compute_y_limits(sampled_curves, crit_y if not bounds_explicit else [])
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
