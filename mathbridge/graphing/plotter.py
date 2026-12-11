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


def resolve_output_path(output_path: Path | None, prefix: str = "plot") -> Path:
    """Resolve and create parent directory for a generated graph PNG path."""
    if output_path is None:
        graph_dir = Path(os.environ.get("MATHBRIDGE_GRAPH_DIR", "graphs"))
        graph_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        return graph_dir / f"{prefix}_{stamp}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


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

    output_path = resolve_output_path(output_path, prefix="plot")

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


def _sample_surface_grid(expr: Expr, var_x: Symbol, var_y: Symbol, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Evaluate a 2-variable expression over (X, Y) meshgrid, masking complex values and poles."""
    if not expr.free_symbols:
        val = complex(expr.evalf())
        if abs(val.imag) > 1e-7 or not np.isfinite(val.real):
            return np.full_like(X, np.nan, dtype=float)
        return np.full_like(X, float(val.real), dtype=float)

    fn = lambdify([var_x, var_y], expr, modules=["numpy"])
    Z = np.full(X.size, np.nan, dtype=float)
    xf, yf = X.ravel(), Y.ravel()
    try:
        with np.errstate(all="ignore"):
            raw = np.asarray(fn(xf, yf))
        if raw.ndim == 0:
            raw = np.full(xf.size, raw.item())
        for idx, val in enumerate(raw):
            if np.iscomplexobj(val):
                if abs(np.imag(val)) > 1e-7:
                    continue
                rval = float(np.real(val))
            else:
                rval = float(val)
            if np.isfinite(rval) and abs(rval) < 1e6:
                Z[idx] = rval
    except Exception:
        for idx in range(xf.size):
            try:
                with np.errstate(all="ignore"):
                    val = fn(float(xf[idx]), float(yf[idx]))
                if np.iscomplexobj(val):
                    if abs(np.imag(val)) > 1e-7:
                        continue
                    rval = float(np.real(val))
                else:
                    rval = float(val)
                if np.isfinite(rval) and abs(rval) < 1e6:
                    Z[idx] = rval
            except Exception:
                continue

    Z = Z.reshape(X.shape)
    finite = Z[np.isfinite(Z)]
    if finite.size > 0:
        p1, p99 = float(np.percentile(finite, 1)), float(np.percentile(finite, 99))
        span = max(p99 - p1, 1.0)
        hi_cap = p99 + 3.0 * span
        lo_cap = p1 - 3.0 * span
        if float(np.max(finite)) > hi_cap or float(np.min(finite)) < lo_cap:
            Z = np.where((Z > hi_cap) | (Z < lo_cap), np.nan, Z)
    return Z


def plot_surface_3d(
    expressions: tuple[Expr, ...],
    vars_2d: tuple[Symbol, Symbol],
    bounds_2d: tuple[tuple[float, float], tuple[float, float]],
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Plot one or more 3D surfaces z = f(x, y) over [x_min, x_max] x [y_min, y_max] to PNG."""
    (x_min, x_max), (y_min, y_max) = bounds_2d
    if x_min >= x_max or y_min >= y_max:
        raise ValueError("3D graph bounds must have lower bound < upper bound.")

    var_x, var_y = vars_2d
    gx = np.linspace(x_min, x_max, 90)
    gy = np.linspace(y_min, y_max, 90)
    X, Y = np.meshgrid(gx, gy)

    sampled = [_sample_surface_grid(expr, var_x, var_y, X, Y) for expr in expressions]
    total_points = sum(int(np.sum(np.isfinite(z))) for z in sampled)
    if total_points == 0:
        raise ValueError("No real finite points found in the specified 3D domain to plot.")

    out_file = resolve_output_path(output_path, prefix="surface3d")
    fig = plt.figure(figsize=(9, 6), dpi=150)
    ax = fig.add_subplot(111, projection="3d")

    cmaps = ("viridis", "plasma", "coolwarm")
    summaries: list[dict[str, Any]] = []
    all_finite = np.concatenate([z[np.isfinite(z)] for z in sampled if np.any(np.isfinite(z))])
    z_low, z_high = float(np.min(all_finite)), float(np.max(all_finite))
    if z_low == z_high:
        z_low, z_high = z_low - 1.0, z_high + 1.0

    for idx, (expr, Z) in enumerate(zip(expressions, sampled)):
        finite = Z[np.isfinite(Z)]
        label = format_math(expr)
        if finite.size:
            surf = ax.plot_surface(
                X,
                Y,
                Z,
                cmap=cmaps[idx % len(cmaps)],
                edgecolor="none",
                alpha=0.88 if len(expressions) > 1 else 0.94,
            )
            if idx == 0:
                fig.colorbar(surf, ax=ax, shrink=0.72, pad=0.08, label="z")
                if float(np.ptp(finite)) > 1e-9:
                    ax.contour(
                        X,
                        Y,
                        Z,
                        zdir="z",
                        offset=z_low,
                        levels=10,
                        cmap=cmaps[0],
                        alpha=0.45,
                    )
        summaries.append(
            {
                "expr": expr,
                "label": label,
                "points": int(finite.size),
                "min_z": round(float(np.min(finite)), 4) if finite.size else None,
                "max_z": round(float(np.max(finite)), 4) if finite.size else None,
            }
        )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_zlim(z_low, z_high)
    ax.set_xlabel(str(var_x))
    ax.set_ylabel(str(var_y))
    ax.set_zlabel("z")
    title = ",  ".join(f"z = {s['label']}" for s in summaries)
    ax.set_title(title if len(title) <= 65 else f"3D Surface Plot ({len(summaries)} surfaces)")
    fig.tight_layout()
    fig.savefig(out_file)
    plt.close(fig)

    return {
        "image_path": str(out_file.resolve()),
        "x_range": (x_min, x_max),
        "y_range": (y_min, y_max),
        "variables": vars_2d,
        "total_points": total_points,
        "surfaces": summaries,
    }
