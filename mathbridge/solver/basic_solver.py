"""Solve basic expressions, squares, and algebraic equations using SymPy."""

from dataclasses import dataclass
from typing import Any

from sympy import Abs, Add, Derivative, Eq, FiniteSet, Integral, Mul, N, Pow, S, Symbol, checkodesol, classify_ode, diff, dsolve, exp, expand, factor, integrate, lambdify, limit, oo, series, simplify, solve, solveset
from sympy.calculus.util import AccumBounds

from mathbridge.classifier.problem_classifier import ProblemClassification
from mathbridge.parser.expression_parser import ParsedProblem


@dataclass(frozen=True)
class SolveResult:
    """Output returned by the basic solver."""

    category: str
    label: str
    answer: Any
    extra: dict[str, Any]


def safe_real_diff(expr, *vars_seq):
    """Differentiate with real assumptions when Abs() appears so complex re/im branches don't leak."""
    if not expr.has(Abs):
        return diff(expr, *vars_seq)
    unique_vars = {v for v in vars_seq if isinstance(v, Symbol)} | set(expr.free_symbols)
    to_real = {v: Symbol(v.name, real=True) for v in unique_vars}
    back = {rv: orig for orig, rv in to_real.items()}
    real_vars = [to_real.get(v, v) for v in vars_seq]
    return diff(expr.subs(to_real), *real_vars).subs(back)


def safe_real_integrate(expr, *args, **kwargs):
    """Integrate with real assumptions when Abs() appears so real piecewise antiderivatives resolve."""
    if not expr.has(Abs):
        return integrate(expr, *args, **kwargs)
    arg_vars = {a[0] if isinstance(a, tuple) else a for a in args}
    unique_vars = {v for v in arg_vars if isinstance(v, Symbol)} | set(expr.free_symbols)
    to_real = {v: Symbol(v.name, real=True) for v in unique_vars}
    back = {rv: orig for orig, rv in to_real.items()}
    real_args = [
        (to_real.get(a[0], a[0]), a[1], a[2]) if isinstance(a, tuple) else to_real.get(a, a)
        for a in args
    ]
    return integrate(expr.subs(to_real), *real_args, **kwargs).subs(back)


def numeric_multi_quadrature(expr, ordered_bounds: list[tuple[Symbol, Any, Any]], dps: int = 7):
    """Evaluate an iterated N-D definite integral numerically via nested mpmath.quad."""
    import mpmath

    axes = [var for var, _, _ in ordered_bounds]
    f_num = lambdify(axes, expr, "mpmath")
    bound_fns = []
    for idx, (_var, lo, hi) in enumerate(ordered_bounds):
        outer_vars = axes[idx + 1 :]
        lo_fn = lambdify(outer_vars, lo, "mpmath") if (outer_vars and lo.free_symbols) else None
        hi_fn = lambdify(outer_vars, hi, "mpmath") if (outer_vars and hi.free_symbols) else None
        bound_fns.append((lo, hi, outer_vars, lo_fn, hi_fn))

    quad_kwargs = {"maxdegree": 3} if len(axes) >= 3 else {}

    def _quad_level(level: int, env: dict):
        var = axes[level]
        lo, hi, outer_vars, lo_fn, hi_fn = bound_fns[level]
        lo_val = lo_fn(*[env[v] for v in outer_vars]) if lo_fn is not None else complex(N(lo))
        hi_val = hi_fn(*[env[v] for v in outer_vars]) if hi_fn is not None else complex(N(hi))
        if level == 0:
            return mpmath.quad(
                lambda val: f_num(*[val if a == var else env[a] for a in axes]),
                [lo_val, hi_val],
                **quad_kwargs,
            )
        return mpmath.quad(
            lambda val: _quad_level(level - 1, {**env, var: val}),
            [lo_val, hi_val],
            **quad_kwargs,
        )

    with mpmath.workdps(dps):
        val = complex(_quad_level(len(axes) - 1, {}))
    return val.real if abs(val.imag) <= 1e-8 else val


def match_exp_cancellation(expr, var):
    """Match textbook integrals of the form e^(k*x) * (k*f(x) + f'(x)) -> e^(k*x) * f(x)."""
    if not isinstance(expr, Mul):
        return None
    exp_factors = [
        arg for arg in expr.args if isinstance(arg, exp) and arg.args and arg.args[0].has(var)
    ]
    if len(exp_factors) != 1:
        return None
    exp_part = exp_factors[0]
    exponent = exp_part.args[0]
    k = simplify(diff(exponent, var))
    if k == 0 or k.has(var):
        return None

    rest = simplify(expr / exp_part)
    expanded_rest = expand(rest)
    for term in Add.make_args(rest) + Add.make_args(expanded_rest):
        f_candidate = simplify(term / k)
        if simplify(k * f_candidate + diff(f_candidate, var) - rest) == 0:
            return exp_part, f_candidate, simplify(exp_part * f_candidate)
    return None


_DEFAULT_AXES = ("x", "y", "z", "w", "u", "v", "t")


def _resolve_multi_vars(problem: ParsedProblem, count: int) -> list[Symbol]:
    """Pick an ordered list of `count` distinct integration variables."""
    if len(set(problem.wrt_vars)) != len(problem.wrt_vars):
        raise ValueError("Multiple integral variables must be distinct.")
    chosen: list[Symbol] = []
    for sym in list(problem.wrt_vars) + list(problem.variables):
        if sym not in chosen:
            chosen.append(sym)
        if len(chosen) == count:
            return chosen
    for name in _DEFAULT_AXES:
        cand = Symbol(name)
        if cand not in chosen:
            chosen.append(cand)
        if len(chosen) == count:
            return chosen
    idx = 1
    while len(chosen) < count:
        cand = Symbol(f"x{idx}")
        if cand not in chosen:
            chosen.append(cand)
        idx += 1
    return chosen


def _order_multi_bounds(problem: ParsedProblem) -> list[tuple[Symbol, Any, Any]]:
    """Topologically order N bounds from innermost to outermost so outer bounds stay independent."""
    raw_bounds = problem.multi_limits or problem.double_limits
    assert raw_bounds is not None
    default_vars = _resolve_multi_vars(problem, len(raw_bounds))

    resolved: list[tuple[Symbol, Any, Any]] = []
    seen: set[Symbol] = set()
    for idx, (opt_var, lower, upper) in enumerate(raw_bounds):
        var = opt_var or default_vars[idx]
        if var in seen:
            raise ValueError("Multiple integral variables must be distinct.")
        seen.add(var)
        resolved.append((var, lower, upper))

    remaining = list(resolved)
    outer_to_inner: list[tuple[Symbol, Any, Any]] = []
    while remaining:
        rem_vars = {item[0] for item in remaining}
        # Pick the last independent bound so rectangular bounds preserve written (x, y, z) inner->outer order.
        chosen_idx = None
        for idx in range(len(remaining) - 1, -1, -1):
            var, lower, upper = remaining[idx]
            other_vars = rem_vars - {var}
            if not (lower.free_symbols & other_vars) and not (upper.free_symbols & other_vars):
                chosen_idx = idx
                break
        if chosen_idx is None:
            raise ValueError("Multiple integral bounds cannot depend on each other circularly.")
        outer_to_inner.append(remaining.pop(chosen_idx))

    return list(reversed(outer_to_inner))


def _solve_multi_integral(
    problem: ParsedProblem,
    classification: ProblemClassification,
) -> SolveResult:
    """Solve any 2D, 3D, or N-D iterated indefinite or definite integral."""
    raw_bounds = problem.multi_limits or problem.double_limits
    order = max(2, problem.integral_order, len(raw_bounds) if raw_bounds else 0)

    if raw_bounds is None:
        axes = _resolve_multi_vars(problem, order)
        current = problem.lhs
        stages: list[dict[str, Any]] = []
        has_closed = True
        for var in axes:
            if not has_closed:
                current = Integral(current, var)
                stages.append({"var": var, "limits": None, "result": current})
                continue
            step_res = integrate(current, var)
            if step_res.has(Integral):
                has_closed = False
                current = step_res
            else:
                current = simplify(step_res)
            stages.append({"var": var, "limits": None, "result": current})

        extra: dict[str, Any] = {
            "axes": axes,
            "limits_list": None,
            "stages": stages,
            "has_closed_form": has_closed,
            "is_numerical": False,
        }
        if order == 2:
            extra.update(
                {
                    "inner_var": axes[0],
                    "outer_var": axes[1],
                    "inner_limits": None,
                    "outer_limits": None,
                    "inner_result": stages[0]["result"],
                }
            )
        return SolveResult(
            category=classification.category,
            label=classification.label,
            answer=current,
            extra=extra,
        )

    ordered = _order_multi_bounds(problem)
    axes = [var for var, _, _ in ordered]
    limits_list = [(l, u) for _, l, u in ordered]
    current = problem.lhs
    stages = []
    has_closed = True
    for var, lower, upper in ordered:
        has_radicals = any(
            getattr(p, "exp", 1) != 1 and not getattr(p, "exp", 1).is_Integer
            for root in (current, lower, upper)
            for p in root.atoms(Pow)
        )
        try:
            raw_stage = integrate(
                current,
                (var, lower, upper),
                **({"conds": "none"} if has_radicals else {}),
            )
        except Exception:
            has_closed = False
            stages.append({"var": var, "limits": (lower, upper), "result": Integral(current, (var, lower, upper))})
            current = Integral(problem.lhs, *ordered)
            break
        if raw_stage.has(Integral) or len(str(raw_stage)) > 1500:
            has_closed = False
            stages.append({"var": var, "limits": (lower, upper), "result": Integral(current, (var, lower, upper))})
            current = Integral(problem.lhs, *ordered)
            break
        current = simplify(raw_stage)
        stages.append({"var": var, "limits": (lower, upper), "result": current})

    is_numerical = False
    if current.has(Integral):
        sym_num = N(Integral(problem.lhs, *ordered), 8)
        if sym_num.has(Integral):
            try:
                num_val = numeric_multi_quadrature(problem.lhs, ordered, dps=7)
                current = N(num_val, 8)
            except Exception:
                current = sym_num
        else:
            current = sym_num
        is_numerical = True

    extra = {
        "axes": axes,
        "limits_list": limits_list,
        "stages": stages,
        "has_closed_form": has_closed,
        "is_numerical": is_numerical,
    }
    if len(ordered) == 2:
        extra.update(
            {
                "inner_var": axes[0],
                "outer_var": axes[1],
                "inner_limits": limits_list[0],
                "outer_limits": limits_list[1],
                "inner_result": stages[0]["result"],
            }
        )
    return SolveResult(
        category=classification.category,
        label=classification.label,
        answer=current,
        extra=extra,
    )


def _solve_limit(problem: ParsedProblem, classification: ProblemClassification) -> SolveResult:
    """Evaluate one- or two-sided symbolic limits cleanly, detecting DNE jump/oscillating cases."""
    var = problem.target_var or Symbol("x")
    point = problem.limit_point
    direction = problem.limit_dir
    expr = problem.lhs

    def _is_dne(val) -> bool:
        return isinstance(val, AccumBounds) or str(val) in {"nan", "zoo"}

    def _values_equal(a, b) -> bool:
        if a in (oo, -oo) or b in (oo, -oo):
            return a == b
        return simplify(a - b) == 0

    if direction == "+-" and point not in (oo, -oo):
        left_val = simplify(limit(expr, var, point, dir="-"))
        right_val = simplify(limit(expr, var, point, dir="+"))
        if _is_dne(left_val) or _is_dne(right_val) or not _values_equal(left_val, right_val):
            return SolveResult(
                category="limit",
                label=classification.label,
                answer=None,
                extra={
                    "variable": var,
                    "point": point,
                    "direction": direction,
                    "exists": False,
                    "left": left_val,
                    "right": right_val,
                },
            )
        return SolveResult(
            category="limit",
            label=classification.label,
            answer=right_val,
            extra={
                "variable": var,
                "point": point,
                "direction": direction,
                "exists": True,
                "left": left_val,
                "right": right_val,
            },
        )

    sym_dir = "+" if (direction == "+" or point == -oo) else "-"
    val = simplify(limit(expr, var, point, dir=sym_dir))
    exists = not _is_dne(val)
    return SolveResult(
        category="limit",
        label=classification.label,
        answer=val if exists else None,
        extra={
            "variable": var,
            "point": point,
            "direction": direction,
            "exists": exists,
            "left": val if direction == "-" else None,
            "right": val if direction == "+" else None,
        },
    )


def _solve_taylor(problem: ParsedProblem, classification: ProblemClassification) -> SolveResult:
    """Compute finite Taylor/Maclaurin series polynomial and truncation order."""
    var = problem.target_var or Symbol("x")
    x0 = problem.limit_point
    order_n = problem.series_order
    try:
        series_expr = series(problem.lhs, var, x0=x0, n=order_n)
        poly_part = simplify(series_expr.removeO())
        at_center = poly_part.subs(var, x0)
    except Exception as exc:
        raise ValueError(
            f"Cannot compute Taylor expansion of {problem.lhs} around {var} = {x0}."
        ) from exc

    if at_center.has(oo, -oo) or str(at_center) in {"nan", "zoo"}:
        raise ValueError(
            f"Cannot compute Taylor expansion around {var} = {x0} (singularity or pole at center)."
        )

    return SolveResult(
        category="taylor",
        label=classification.label,
        answer=poly_part,
        extra={
            "variable": var,
            "center": x0,
            "order": order_n,
        },
    )


def _solve_ode(problem: ParsedProblem, classification: ProblemClassification) -> SolveResult:
    """Solve 1st/higher-order ODEs (and optional IVPs) via SymPy dsolve."""
    eq = Eq(problem.lhs, problem.rhs)
    func = problem.ode_func
    ics = problem.ode_ics

    try:
        hints = classify_ode(eq, func)
    except Exception:
        hints = ()

    raw_sol = dsolve(eq, func=func, ics=ics)
    if isinstance(raw_sol, list):
        raw_sol = raw_sol[0]
    sol_eq = Eq(raw_sol.lhs, simplify(raw_sol.rhs))
    return SolveResult(
        category="ode",
        label=classification.label,
        answer=sol_eq,
        extra={
            "eq": eq,
            "func": func,
            "ics": ics,
            "order": problem.ode_order,
            "hints": hints,
        },
    )


def solve_basic_problem(
    problem: ParsedProblem,
    classification: ProblemClassification,
) -> SolveResult:
    """Solve a graph, ODE, limit, series, matrix op, integral, derivative, equation, or expression."""
    if classification.category == "ode":
        return _solve_ode(problem, classification)

    if classification.category == "limit":
        return _solve_limit(problem, classification)

    if classification.category == "taylor":
        return _solve_taylor(problem, classification)

    if classification.category == "graph3d":
        from mathbridge.graphing.plotter import plot_surface_3d

        vars_2d = (problem.variables[0], problem.variables[1])
        plot_data = plot_surface_3d(
            problem.graph_exprs,
            vars_2d,
            problem.graph3d_bounds,
        )
        return SolveResult(
            category="graph3d",
            label=classification.label,
            answer=plot_data["image_path"],
            extra=plot_data,
        )

    if classification.category == "graph":
        from mathbridge.graphing.plotter import plot_expressions

        var = problem.variables[0] if problem.variables else Symbol("x")
        x_min, x_max = problem.graph_bounds
        plot_data = plot_expressions(
            problem.graph_exprs,
            var,
            x_min,
            x_max,
            bounds_explicit=problem.graph_bounds_explicit,
        )
        return SolveResult(
            category="graph",
            label=classification.label,
            answer=plot_data["image_path"],
            extra=plot_data,
        )

    if classification.category == "matrix":
        from mathbridge.solver.matrix_solver import solve_matrix_problem

        data = solve_matrix_problem(problem, classification)
        return SolveResult(
            category="matrix",
            label=classification.label,
            answer=data["answer"],
            extra=data,
        )

    if classification.category in {"double_integral", "multi_integral"}:
        return _solve_multi_integral(problem, classification)

    if classification.category == "integral":
        target = problem.target_var or (
            problem.variables[0] if problem.variables else Symbol("x")
        )
        raw_antideriv = safe_real_integrate(problem.lhs, target)
        has_closed_antideriv = not raw_antideriv.has(Integral)
        if not has_closed_antideriv:
            matched = match_exp_cancellation(problem.lhs, target)
            if matched is not None:
                raw_antideriv = matched[2]
                has_closed_antideriv = True
        antideriv = simplify(raw_antideriv) if has_closed_antideriv else None

        if problem.limits is None:
            return SolveResult(
                category="integral",
                label=classification.label,
                answer=antideriv if has_closed_antideriv else raw_antideriv,
                extra={
                    "variable": target,
                    "limits": None,
                    "has_closed_form": has_closed_antideriv,
                    "is_numerical": False,
                    "antiderivative": antideriv,
                },
            )

        lower, upper = problem.limits
        definite_val = simplify(safe_real_integrate(problem.lhs, (target, lower, upper)))
        if definite_val.has(Integral):
            num_val = N(Integral(problem.lhs, (target, lower, upper)), 8)
            return SolveResult(
                category="integral",
                label=classification.label,
                answer=num_val,
                extra={
                    "variable": target,
                    "limits": (lower, upper),
                    "has_closed_form": False,
                    "is_numerical": True,
                    "antiderivative": antideriv,
                },
            )

        return SolveResult(
            category="integral",
            label=classification.label,
            answer=definite_val,
            extra={
                "variable": target,
                "limits": (lower, upper),
                "has_closed_form": True,
                "is_numerical": False,
                "antiderivative": antideriv,
            },
        )

    if classification.category == "partial_derivative":
        if len(problem.wrt_vars) > 1:
            answer = simplify(safe_real_diff(problem.lhs, *problem.wrt_vars))
            return SolveResult(
                category="partial_derivative",
                label=classification.label,
                answer=answer,
                extra={"mode": "mixed", "wrt_vars": problem.wrt_vars},
            )
        if problem.target_var is not None or len(problem.variables) <= 1:
            target = problem.target_var or (
                problem.variables[0] if problem.variables else Symbol("x")
            )
            answer = simplify(safe_real_diff(problem.lhs, target))
            constants = [v for v in problem.variables if v != target]
            return SolveResult(
                category="partial_derivative",
                label=classification.label,
                answer=answer,
                extra={"mode": "single", "variable": target, "constants": constants},
            )
        partials = {var: simplify(safe_real_diff(problem.lhs, var)) for var in problem.variables}
        return SolveResult(
            category="partial_derivative",
            label=classification.label,
            answer=partials,
            extra={"mode": "all", "variables": problem.variables},
        )

    if classification.category == "derivative":
        target = problem.target_var or (
            problem.variables[0] if problem.variables else Symbol("x")
        )
        wrt_seq = problem.wrt_vars if len(problem.wrt_vars) > 1 else (target,)
        order = len(wrt_seq)
        raw_derivative = safe_real_diff(problem.lhs, *wrt_seq)
        simplified_derivative = simplify(raw_derivative)
        return SolveResult(
            category="derivative",
            label=classification.label,
            answer=simplified_derivative,
            extra={"variable": target, "raw_derivative": raw_derivative, "order": order},
        )

    if classification.category == "system":
        equations = [Eq(lhs, rhs) for lhs, rhs in problem.equations]
        solutions = solve(equations, problem.variables, dict=True)
        return SolveResult(
            category="system",
            label=classification.label,
            answer=solutions,
            extra={"variables": problem.variables},
        )

    if classification.category == "equation":
        target = problem.variables[0]
        equation = Eq(problem.lhs, problem.rhs)
        diff_expr = simplify(problem.lhs - problem.rhs)
        if diff_expr == 0:
            return SolveResult(
                category=classification.category,
                label=classification.label,
                answer=[],
                extra={"variable": target, "factored": diff_expr, "status": "identity"},
            )

        try:
            roots = solve(equation, target)
        except NotImplementedError:
            sol_set = solveset(equation, target, domain=S.Reals)
            if isinstance(sol_set, FiniteSet):
                roots = sorted(sol_set, key=lambda r: float(N(r)))
            else:
                real_var = Symbol(target.name, real=True)
                roots = [
                    r.subs(real_var, target)
                    for r in solve(equation.subs(target, real_var), real_var)
                ]

        status = (
            "solved"
            if roots
            else ("contradiction" if not diff_expr.free_symbols else "no_solution")
        )
        factored = factor(problem.lhs - problem.rhs)
        return SolveResult(
            category=classification.category,
            label=classification.label,
            answer=roots,
            extra={"variable": target, "factored": factored, "status": status},
        )

    if classification.category == "equality_check":
        is_equal = simplify(problem.lhs - problem.rhs) == 0
        return SolveResult(
            category=classification.category,
            label=classification.label,
            answer=is_equal,
            extra={
                "lhs_simplified": simplify(problem.lhs),
                "rhs_simplified": simplify(problem.rhs),
            },
        )

    simplified = simplify(problem.lhs)
    expanded = expand(problem.lhs)
    return SolveResult(
        category=classification.category,
        label=classification.label,
        answer=simplified,
        extra={"expanded": expanded},
    )
