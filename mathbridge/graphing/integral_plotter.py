"""Generate automatic 2D shaded-area and 3D surface/volume PNG plots for solved integrals."""

from pathlib import Path
from typing import Any

import numpy as np
from sympy import N, Symbol, lambdify, oo

from mathbridge.graphing.plotter import (
    _auto_x_range,
    _compute_y_limits,
    _sample_expression,
    resolve_output_path,
)
import matplotlib.pyplot as plt

from mathbridge.steps.formatter import format_math


def _real_float(expr, subs_map: dict[Symbol, Any] | None = None) -> float | None:
    """Evaluate a SymPy expression to a finite real float, or return None."""
    try:
        val = expr.subs(subs_map) if subs_map else expr
        cval = complex(N(val))
        if abs(cval.imag) > 1e-7 or not np.isfinite(cval.real):
            return None
        return float(cval.real)
    except Exception:
        return None


def _eval_array_fn(expr, vars_ordered: list[Symbol], grids: list[np.ndarray]) -> np.ndarray | None:
    """Evaluate a SymPy expression over NumPy meshgrids, returning None if complex/empty."""
    if not expr.free_symbols:
        const_val = _real_float(expr)
        if const_val is None:
            return None
        return np.full_like(grids[0], const_val, dtype=float)

    fn = lambdify(vars_ordered, expr, modules=["numpy"])
    shape = grids[0].shape
    flat_inputs = [g.ravel() for g in grids]
    out = np.full(flat_inputs[0].size, np.nan, dtype=float)
    try:
        with np.errstate(all="ignore"):
            raw = np.asarray(fn(*flat_inputs))
        if raw.ndim == 0:
            raw = np.full(out.size, raw.item())
        for idx, val in enumerate(raw):
            if np.iscomplexobj(val):
                if abs(np.imag(val)) > 1e-7:
                    continue
                rval = float(np.real(val))
            else:
                rval = float(val)
            if np.isfinite(rval) and abs(rval) < 1e7:
                out[idx] = rval
    except Exception:
        for idx in range(out.size):
            try:
                args = [float(arr[idx]) for arr in flat_inputs]
                with np.errstate(all="ignore"):
                    val = fn(*args)
                if np.iscomplexobj(val):
                    if abs(np.imag(val)) > 1e-7:
                        continue
                    rval = float(np.real(val))
                else:
                    rval = float(val)
                if np.isfinite(rval) and abs(rval) < 1e7:
                    out[idx] = rval
            except Exception:
                continue

    if not np.any(np.isfinite(out)):
        return None
    return out.reshape(shape)


def _plot_1d_integral(problem, result, output_path: Path | None) -> dict[str, Any] | None:
    """Plot 1D integrand with shaded definite area or alongside its antiderivative."""
    var: Symbol = result.extra["variable"]
    integrand = problem.lhs
    if integrand.free_symbols - {var}:
        return None

    limits = result.extra["limits"]
    is_definite = limits is not None

    if is_definite:
        lo_raw, hi_raw = limits
        lo_num = -8.0 if lo_raw == -oo else (8.0 if lo_raw == oo else _real_float(lo_raw))
        hi_num = 8.0 if hi_raw == oo else (-8.0 if hi_raw == -oo else _real_float(hi_raw))
        if lo_num is None or hi_num is None:
            return None
        if lo_raw == -oo and hi_raw != oo and np.isfinite(hi_num):
            lo_num = hi_num - 8.0
        elif hi_raw == oo and lo_raw != -oo and np.isfinite(lo_num):
            hi_num = lo_num + 8.0

        span_lo, span_hi = min(lo_num, hi_num), max(lo_num, hi_num)
        width = max(span_hi - span_lo, 1.0)
        pad = max(0.5, 0.22 * width)
        x_min, x_max = span_lo - pad, span_hi + pad
        x_vals = np.linspace(x_min, x_max, 2400)
        y_vals = _sample_expression(integrand, var, x_vals)
        if not np.any(np.isfinite(y_vals)):
            return None

        out_file = resolve_output_path(output_path, prefix="integral_1d")
        fig, ax = plt.subplots(figsize=(8.5, 5), dpi=150)
        ax.axhline(0, color="#64748b", linewidth=0.9)
        ax.axvline(0, color="#64748b", linewidth=0.9)
        ax.grid(True, linestyle="--", alpha=0.35)

        ax.plot(x_vals, y_vals, linewidth=2.2, color="#1d4ed8", label=f"f({var}) = {format_math(integrand)}")
        in_region = (x_vals >= span_lo) & (x_vals <= span_hi) & np.isfinite(y_vals)
        if np.any(in_region & (y_vals >= 0)):
            ax.fill_between(
                x_vals, 0, y_vals, where=in_region & (y_vals >= 0), color="#3b82f6", alpha=0.25, label="Positive area"
            )
        if np.any(in_region & (y_vals < 0)):
            ax.fill_between(
                x_vals, 0, y_vals, where=in_region & (y_vals < 0), color="#ef4444", alpha=0.25, label="Negative area"
            )
        ax.axvline(lo_num, color="#0f172a", linestyle="--", linewidth=1.0, alpha=0.65)
        ax.axvline(hi_num, color="#0f172a", linestyle="--", linewidth=1.0, alpha=0.65)

        y_low, y_high = _compute_y_limits([y_vals], [])
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(min(y_low, -0.1 * max(1.0, abs(y_high))), max(y_high, 0.1 * max(1.0, abs(y_low))))
        ax.set_xlabel(str(var))
        ax.set_ylabel("y")
        title = f"∫[{format_math(lo_raw)}..{format_math(hi_raw)}] ({format_math(integrand)}) d{var} = {format_math(result.answer)}"
        ax.set_title(title if len(title) <= 72 else f"Definite Integral Area: [{format_math(lo_raw)}..{format_math(hi_raw)}]")
        ax.legend(loc="best")
        fig.tight_layout()
        fig.savefig(out_file)
        plt.close(fig)
        return {"image_path": str(out_file.resolve()), "kind": "integral_1d_definite"}

    # Indefinite 1D: plot integrand f(x) and antiderivative F(x) (C=0) when closed-form exists.
    antideriv = result.extra.get("antiderivative")
    curves = [integrand]
    if result.extra.get("has_closed_form") and antideriv is not None and not (antideriv.free_symbols - {var}):
        curves.append(antideriv)

    x_min, x_max, crit_y = _auto_x_range(tuple(curves), var, -6.0, 6.0)
    x_vals = np.linspace(x_min, x_max, 2400)
    sampled = [_sample_expression(c, var, x_vals) for c in curves]
    if not np.any(np.isfinite(sampled[0])):
        return None

    out_file = resolve_output_path(output_path, prefix="integral_1d")
    fig, ax = plt.subplots(figsize=(8.5, 5), dpi=150)
    ax.axhline(0, color="#64748b", linewidth=0.9)
    ax.axvline(0, color="#64748b", linewidth=0.9)
    ax.grid(True, linestyle="--", alpha=0.35)

    ax.plot(x_vals, sampled[0], linewidth=2.1, color="#1d4ed8", label=f"Integrand f({var}) = {format_math(integrand)}")
    valid_curves = [sampled[0]]
    if len(sampled) > 1 and np.any(np.isfinite(sampled[1])):
        ax.plot(
            x_vals,
            sampled[1],
            linewidth=2.1,
            linestyle="--",
            color="#ea580c",
            label=f"Antiderivative F({var}) = {format_math(antideriv)}",
        )
        valid_curves.append(sampled[1])

    y_low, y_high = _compute_y_limits(valid_curves, crit_y)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_low, y_high)
    ax.set_xlabel(str(var))
    ax.set_ylabel("y")
    title = f"∫ ({format_math(integrand)}) d{var}"
    ax.set_title(title if len(title) <= 70 else "Indefinite Integral Curve")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_file)
    plt.close(fig)
    return {"image_path": str(out_file.resolve()), "kind": "integral_1d_indefinite"}


def _plot_2d_integral(problem, result, output_path: Path | None) -> dict[str, Any] | None:
    """Plot 2D region heatmap/contour alongside 3D surface z = f(x, y) for double integrals."""
    axes: list[Symbol] = result.extra["axes"]
    if len(axes) != 2 or (problem.lhs.free_symbols - set(axes)):
        return None

    limits_list = result.extra["limits_list"]
    n_grid = 65
    if limits_list is not None:
        inner_var, (in_lo_expr, in_hi_expr) = axes[0], limits_list[0]
        outer_var, (out_lo_expr, out_hi_expr) = axes[1], limits_list[1]
        if (out_lo_expr.free_symbols | out_hi_expr.free_symbols):
            return None
        if (in_lo_expr.free_symbols | in_hi_expr.free_symbols) - {outer_var}:
            return None
        out_lo = _real_float(out_lo_expr)
        out_hi = _real_float(out_hi_expr)
        if out_lo is None or out_hi is None:
            return None

        outer_1d = np.linspace(out_lo, out_hi, n_grid)
        s_param = np.linspace(0.0, 1.0, n_grid)
        outer_grid = np.repeat(outer_1d[:, None], n_grid, axis=1)
        inner_grid = np.full((n_grid, n_grid), np.nan, dtype=float)
        lo_fn = lambdify(outer_var, in_lo_expr, modules=["numpy"]) if in_lo_expr.has(outer_var) else None
        hi_fn = lambdify(outer_var, in_hi_expr, modules=["numpy"]) if in_hi_expr.has(outer_var) else None
        const_in_lo = None if lo_fn is not None else _real_float(in_lo_expr)
        const_in_hi = None if hi_fn is not None else _real_float(in_hi_expr)

        for i, ov in enumerate(outer_1d):
            lo_val = float(np.real(lo_fn(float(ov)))) if lo_fn is not None else const_in_lo
            hi_val = float(np.real(hi_fn(float(ov)))) if hi_fn is not None else const_in_hi
            if lo_val is None or hi_val is None or not (np.isfinite(lo_val) and np.isfinite(hi_val)):
                continue
            inner_grid[i, :] = lo_val + s_param * (hi_val - lo_val)

        if not np.any(np.isfinite(inner_grid)):
            return None
        coord_map = {inner_var: inner_grid, outer_var: outer_grid}
    else:
        g1 = np.linspace(-3.0, 3.0, n_grid)
        g2 = np.linspace(-3.0, 3.0, n_grid)
        gx, gy = np.meshgrid(g1, g2)
        coord_map = {axes[0]: gx, axes[1]: gy}

    disp_axes = sorted(axes, key=lambda sym: sym.name)
    X, Y = coord_map[disp_axes[0]], coord_map[disp_axes[1]]
    Z = _eval_array_fn(problem.lhs, disp_axes, [X, Y])
    if Z is None:
        return None

    out_file = resolve_output_path(output_path, prefix="integral_2d")
    fig = plt.figure(figsize=(12, 5.2), dpi=150)

    ax2d = fig.add_subplot(1, 2, 1)
    ax2d.grid(True, linestyle="--", alpha=0.35)
    finite_z = Z[np.isfinite(Z)]
    if float(np.ptp(finite_z)) < 1e-9:
        ax2d.contourf(X, Y, np.where(np.isfinite(Z), Z, 0.0), levels=2, cmap="viridis")
    else:
        mesh = ax2d.contourf(X, Y, Z, levels=36, cmap="viridis")
        fig.colorbar(mesh, ax=ax2d, shrink=0.85, pad=0.04, label=f"f({disp_axes[0]}, {disp_axes[1]})")
    if limits_list is not None:
        ax2d.plot(X[:, 0], Y[:, 0], color="#0f172a", linewidth=1.6)
        ax2d.plot(X[:, -1], Y[:, -1], color="#0f172a", linewidth=1.6)
        ax2d.plot(X[0, :], Y[0, :], color="#0f172a", linewidth=1.6)
        ax2d.plot(X[-1, :], Y[-1, :], color="#0f172a", linewidth=1.6)
    ax2d.set_xlabel(str(disp_axes[0]))
    ax2d.set_ylabel(str(disp_axes[1]))
    ax2d.set_title("2D Integration Region")

    ax3d = fig.add_subplot(1, 2, 2, projection="3d")
    surf = ax3d.plot_surface(
        X,
        Y,
        np.where(np.isfinite(Z), Z, np.nan),
        cmap="viridis",
        edgecolor="none",
        alpha=0.92,
    )
    ax3d.set_xlabel(str(disp_axes[0]))
    ax3d.set_ylabel(str(disp_axes[1]))
    ax3d.set_zlabel(f"f({disp_axes[0]}, {disp_axes[1]})")
    ax3d.set_title(f"Surface z = {format_math(problem.lhs)}")
    fig.colorbar(surf, ax=ax3d, shrink=0.72, pad=0.1)

    fig.suptitle(
        f"∬ ({format_math(problem.lhs)}) d{axes[0]} d{axes[1]}"
        + (f" = {format_math(result.answer)}" if limits_list is not None else ""),
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out_file)
    plt.close(fig)
    return {"image_path": str(out_file.resolve()), "kind": "integral_2d"}


def _plot_3d_integral(problem, result, output_path: Path | None) -> dict[str, Any] | None:
    """Plot 3D integration domain & scalar field intensity for triple integrals."""
    axes: list[Symbol] = result.extra["axes"]
    if len(axes) != 3 or (problem.lhs.free_symbols - set(axes)):
        return None

    limits_list = result.extra["limits_list"]
    n_pts = 15
    if limits_list is not None:
        v1, (lo1_e, hi1_e) = axes[0], limits_list[0]
        v2, (lo2_e, hi2_e) = axes[1], limits_list[1]
        v3, (lo3_e, hi3_e) = axes[2], limits_list[2]
        if (lo3_e.free_symbols | hi3_e.free_symbols):
            return None
        if (lo2_e.free_symbols | hi2_e.free_symbols) - {v3}:
            return None
        if (lo1_e.free_symbols | hi1_e.free_symbols) - {v2, v3}:
            return None

        lo3, hi3 = _real_float(lo3_e), _real_float(hi3_e)
        if lo3 is None or hi3 is None:
            return None

        lo2_fn = lambdify(v3, lo2_e, modules=["numpy"]) if lo2_e.has(v3) else None
        hi2_fn = lambdify(v3, hi2_e, modules=["numpy"]) if hi2_e.has(v3) else None
        c_lo2 = None if lo2_fn is not None else _real_float(lo2_e)
        c_hi2 = None if hi2_fn is not None else _real_float(hi2_e)

        lo1_fn = lambdify([v2, v3], lo1_e, modules=["numpy"]) if lo1_e.free_symbols else None
        hi1_fn = lambdify([v2, v3], hi1_e, modules=["numpy"]) if hi1_e.free_symbols else None
        c_lo1 = None if lo1_fn is not None else _real_float(lo1_e)
        c_hi1 = None if hi1_fn is not None else _real_float(hi1_e)

        s_vals = np.linspace(0.0, 1.0, n_pts)
        v3_arr = np.linspace(lo3, hi3, n_pts)
        v1_pts: list[float] = []
        v2_pts: list[float] = []
        v3_pts: list[float] = []

        with np.errstate(all="ignore"):
            for val3 in v3_arr:
                l2 = float(np.real(lo2_fn(float(val3)))) if lo2_fn is not None else c_lo2
                h2 = float(np.real(hi2_fn(float(val3)))) if hi2_fn is not None else c_hi2
                if l2 is None or h2 is None or not (np.isfinite(l2) and np.isfinite(h2)):
                    continue
                for s2 in s_vals:
                    val2 = l2 + s2 * (h2 - l2)
                    l1 = float(np.real(lo1_fn(float(val2), float(val3)))) if lo1_fn is not None else c_lo1
                    h1 = float(np.real(hi1_fn(float(val2), float(val3)))) if hi1_fn is not None else c_hi1
                    if l1 is None or h1 is None or not (np.isfinite(l1) and np.isfinite(h1)):
                        continue
                    row1 = l1 + s_vals * (h1 - l1)
                    v1_pts.extend(row1.tolist())
                    v2_pts.extend([val2] * n_pts)
                    v3_pts.extend([float(val3)] * n_pts)

        if not v1_pts:
            return None
        coord_map = {
            v1: np.asarray(v1_pts, dtype=float),
            v2: np.asarray(v2_pts, dtype=float),
            v3: np.asarray(v3_pts, dtype=float),
        }
    else:
        grid_1d = np.linspace(-2.0, 2.0, 13)
        g1, g2, g3 = np.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
        coord_map = {axes[0]: g1.ravel(), axes[1]: g2.ravel(), axes[2]: g3.ravel()}

    disp_axes = sorted(axes, key=lambda sym: sym.name)
    X, Y, Z = coord_map[disp_axes[0]], coord_map[disp_axes[1]], coord_map[disp_axes[2]]
    F = _eval_array_fn(problem.lhs, disp_axes, [X, Y, Z])
    if F is None:
        return None

    mask = np.isfinite(F)
    X, Y, Z, F = X[mask], Y[mask], Z[mask], F[mask]
    if X.size == 0:
        return None

    out_file = resolve_output_path(output_path, prefix="integral_3d")
    fig = plt.figure(figsize=(8.5, 6), dpi=150)
    ax3d = fig.add_subplot(111, projection="3d")

    if float(np.ptp(F)) < 1e-9:
        ax3d.scatter(X, Y, Z, color="#2563eb", alpha=0.35, s=14, label=f"Region (f = {format_math(problem.lhs)})")
        ax3d.legend(loc="best")
    else:
        sc = ax3d.scatter(X, Y, Z, c=F, cmap="plasma", alpha=0.45, s=15)
        fig.colorbar(sc, ax=ax3d, shrink=0.72, pad=0.1, label=f"f({disp_axes[0]}, {disp_axes[1]}, {disp_axes[2]})")

    ax3d.set_xlabel(str(disp_axes[0]))
    ax3d.set_ylabel(str(disp_axes[1]))
    ax3d.set_zlabel(str(disp_axes[2]))
    title = f"∭ ({format_math(problem.lhs)}) d{axes[0]} d{axes[1]} d{axes[2]}" + (
        f" = {format_math(result.answer)}" if limits_list is not None else ""
    )
    ax3d.set_title(title if len(title) <= 68 else "Triple Integral 3D Volume & Field")
    fig.tight_layout()
    fig.savefig(out_file)
    plt.close(fig)
    return {"image_path": str(out_file.resolve()), "kind": "integral_3d"}


def plot_integral(problem, result, output_path: Path | None = None) -> dict[str, Any] | None:
    """Automatically plot 1D, 2D double, or 3D triple integrals when numerically plottable."""
    if result.category == "integral":
        return _plot_1d_integral(problem, result, output_path)
    if result.category in {"double_integral", "multi_integral"}:
        order = len(result.extra["axes"])
        if order == 2:
            return _plot_2d_integral(problem, result, output_path)
        if order == 3:
            return _plot_3d_integral(problem, result, output_path)
    return None
