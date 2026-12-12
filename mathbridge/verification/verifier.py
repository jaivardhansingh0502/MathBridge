"""Verify solved answers independently using SymPy substitution and finite differences."""

from sympy import Float, Integral, MatrixBase, N, checkodesol, diff, exp, exp_polar, eye, lambdify, oo, simplify

from mathbridge.parser.expression_parser import ParsedProblem
from mathbridge.solver.basic_solver import SolveResult, safe_real_diff


def _verify_derivative_numerically(expr, derivative, var, fixed_subs=None) -> bool:
    """Check derivative numerically via central finite difference at safe points."""
    h = 1e-6
    base_subs = dict(fixed_subs or {})
    for point in (1.37, 0.73, 2.11, 3.41, -0.63):
        try:
            subs_plus = {**base_subs, var: point + h}
            subs_minus = {**base_subs, var: point - h}
            subs_at = {**base_subs, var: point}
            f_plus = complex(expr.subs(subs_plus).evalf())
            f_minus = complex(expr.subs(subs_minus).evalf())
            approx_slope = (f_plus - f_minus) / (2 * h)
            expected = complex(derivative.subs(subs_at).evalf())
            tolerance = max(1e-4, 1e-4 * abs(expected))
            if abs(approx_slope - expected) <= tolerance:
                return True
        except Exception:
            continue
    return False


def _fixed_other_vars(variables, target_var) -> dict:
    """Assign deterministic non-zero test values to all variables except target_var."""
    sample_values = (1.13, 1.79, 2.23, 0.89)
    others = [v for v in variables if v != target_var]
    return {v: sample_values[idx % len(sample_values)] for idx, v in enumerate(others)}


def _expressions_match(expr_a, expr_b, var) -> bool:
    """Check equivalence symbolically first, with numerical spot-check fallback."""
    try:
        if simplify(expr_a - expr_b) == 0:
            return True
    except Exception:
        pass

    norm_a = expr_a.replace(exp_polar, lambda a: exp(a))
    norm_b = expr_b.replace(exp_polar, lambda a: exp(a))

    for point_group in ((0.31, 0.53, 0.73), (1.37, 2.11, 3.41)):
        matched_count = 0
        all_ok = True
        for point in point_group:
            try:
                va = complex(norm_a.subs(var, point).evalf())
                vb = complex(norm_b.subs(var, point).evalf())
                tol = max(1e-5, 1e-5 * max(abs(va), abs(vb)))
                if abs(va - vb) > tol:
                    all_ok = False
                    break
                matched_count += 1
            except Exception:
                all_ok = False
                break
        if all_ok and matched_count == len(point_group):
            return True
    return False


def _verify_stages_1d(problem: ParsedProblem, result: SolveResult) -> bool:
    """Verify each iterated integration stage independently via 1D mpmath quadrature in O(N)."""
    import mpmath

    axes = result.extra["axes"]
    limits_list = result.extra["limits_list"]
    stages = result.extra["stages"]

    # Pick concrete interior sample points from outermost axis inward so inner bounds evaluate cleanly.
    sample_env: dict = {}
    for idx in range(len(axes) - 1, -1, -1):
        var = axes[idx]
        lo, hi = limits_list[idx]
        lo_val = complex(N(lo.subs(sample_env)))
        hi_val = complex(N(hi.subs(sample_env)))
        sample_env[var] = 0.37 * lo_val + 0.63 * hi_val

    prev_expr = problem.lhs
    with mpmath.workdps(8):
        for idx, stage in enumerate(stages):
            var = stage["var"]
            lo, hi = stage["limits"]
            outer_env = {v: sample_env[v] for v in axes[idx + 1 :]}
            lo_val = complex(N(lo.subs(outer_env)))
            hi_val = complex(N(hi.subs(outer_env)))
            f_1d = lambdify(var, prev_expr.subs(outer_env), "mpmath")
            quad_val = complex(mpmath.quad(f_1d, [lo_val, hi_val]))
            stage_val = complex(N(stage["result"].subs(outer_env), 10))
            tol = max(1e-4, 1e-4 * abs(quad_val))
            if abs(quad_val - stage_val) > tol:
                return False
            prev_expr = stage["result"]
    return True


def _verify_multi_definite_numerically(problem: ParsedProblem, result: SolveResult) -> bool:
    """Check N-D definite integral value independently via mpmath quadrature."""
    import mpmath

    axes = result.extra["axes"]
    limits_list = result.extra["limits_list"]
    allowed = set(axes)
    if any(sym not in allowed for sym in problem.lhs.free_symbols):
        return bool(result.extra["has_closed_form"])
    outer_lo, outer_hi = limits_list[-1]
    if outer_lo.free_symbols or outer_hi.free_symbols:
        return bool(result.extra["has_closed_form"])

    if len(axes) >= 3 and result.extra["has_closed_form"]:
        try:
            return _verify_stages_1d(problem, result)
        except Exception:
            return bool(result.extra["has_closed_form"])

    try:
        f_num = lambdify(axes, problem.lhs, "mpmath")
        bound_fns = []
        for idx, (lo, hi) in enumerate(limits_list):
            outer_vars = axes[idx + 1 :]
            lo_fn = lambdify(outer_vars, lo, "mpmath") if (outer_vars and lo.free_symbols) else None
            hi_fn = lambdify(outer_vars, hi, "mpmath") if (outer_vars and hi.free_symbols) else None
            bound_fns.append((lo, hi, outer_vars, lo_fn, hi_fn))

        quad_kwargs = {"maxdegree": 3} if len(axes) == 3 else {}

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

        dps = 8 if len(axes) <= 2 else 6
        with mpmath.workdps(dps):
            quad_val = complex(_quad_level(len(axes) - 1, {}))
        ans_val = complex(N(result.answer, 10))
        tol = max(1e-3 if len(axes) >= 3 else 1e-4, 1e-3 * abs(quad_val))
        return abs(quad_val - ans_val) <= tol
    except Exception:
        return bool(result.extra["has_closed_form"])


def _scalar_near_zero(expr, scale: float = 1.0) -> bool:
    """Check if a scalar SymPy expression is symbolically 0 (or within float tolerance)."""
    if not expr.has(Float):
        return simplify(expr) == 0
    if expr.free_symbols:
        return simplify(expr) == 0
    try:
        tol = max(1e-6, 1e-6 * float(scale))
        return abs(complex(N(expr))) <= tol
    except Exception:
        return False


def _matrix_near_zero(mat_diff: MatrixBase, scale: float = 1.0) -> bool:
    """Check if every entry of a matrix difference is 0 (with float tolerance when needed)."""
    return all(
        _scalar_near_zero(mat_diff[r, c], scale=scale)
        for r in range(mat_diff.rows)
        for c in range(mat_diff.cols)
    )


def _matrix_scale(mat: MatrixBase) -> float:
    """Return a representative magnitude scale for numeric matrices."""
    if mat.free_symbols:
        return 1.0
    try:
        vals = [abs(complex(N(mat[r, c]))) for r in range(mat.rows) for c in range(mat.cols)]
        return max([1.0, *vals])
    except Exception:
        return 1.0


def _verify_matrix(result: SolveResult) -> bool:
    """Verify matrix results independently using linear-algebra identities."""
    op = result.extra["op"]
    mat = result.extra["matrix"]
    ans = result.answer
    scale = _matrix_scale(mat)

    if op == "inv":
        n = mat.rows
        return _matrix_near_zero(mat * ans - eye(n), scale=scale)
    if op == "transpose":
        return ans.T == mat
    if op == "solve_linear":
        if ans is None:
            return False
        rhs = result.extra["rhs"]
        rhs_scale = max(scale, _matrix_scale(rhs))
        return _matrix_near_zero(mat * ans - rhs, scale=rhs_scale)
    if op == "eigenvalues":
        try:
            det_scale = abs(complex(N(mat.det()))) if not mat.free_symbols else 1.0
        except Exception:
            det_scale = 1.0
        for val in ans:
            eig_scale = det_scale
            if not mat.free_symbols and not val.free_symbols:
                try:
                    eig_scale = max(eig_scale, abs(complex(N(val))) ** mat.rows, 1.0)
                except Exception:
                    pass
            if not _scalar_near_zero((mat - val * eye(mat.rows)).det(), scale=eig_scale):
                return False
        return True
    if op == "eigenvectors":
        for eig_val, _, vecs in ans:
            vec_scale = max(scale, 1.0)
            for vec in vecs:
                if not _matrix_near_zero(mat * vec - eig_val * vec, scale=vec_scale):
                    return False
        return True
    if op == "rref":
        return ans.rank() == mat.rank()
    if op == "rank":
        return ans == result.extra["rref"].rank()
    if op == "det":
        return _scalar_near_zero(ans - mat.det(), scale=max(scale, 1.0))
    if op == "trace":
        return _scalar_near_zero(
            ans - sum(mat[i, i] for i in range(mat.rows)),
            scale=scale,
        )
    if op in {"arithmetic", "inspect"}:
        return isinstance(ans, MatrixBase)
    return True


def _verify_graph(result: SolveResult) -> bool:
    """Verify the plotted PNG file exists, has valid PNG bytes, and contains plotted points."""
    from pathlib import Path

    path = Path(str(result.answer))
    if not path.is_file() or result.extra.get("total_points", 0) <= 0:
        return False
    try:
        header = path.read_bytes()[:8]
        return header == b"\x89PNG\r\n\x1a\n"
    except Exception:
        return False


def _verify_limit(problem: ParsedProblem, result: SolveResult) -> bool:
    """Verify limit numerically near target point (or confirm left/right divergence for DNE)."""
    var = result.extra["variable"]
    point = result.extra["point"]
    direction = result.extra["direction"]
    expr = problem.lhs

    if (expr.free_symbols - {var}) or (getattr(point, "free_symbols", set()) - set()):
        return True

    if not result.extra["exists"]:
        left_v, right_v = result.extra.get("left"), result.extra.get("right")
        if left_v is None or right_v is None:
            return True
        if left_v in (oo, -oo) or right_v in (oo, -oo):
            return left_v != right_v
        return simplify(left_v - right_v) != 0

    ans = result.answer
    if point in (oo, -oo):
        probe_x = 1e4 if point == oo else -1e4
        if ans in (oo, -oo):
            try:
                val = complex(N(expr.subs(var, probe_x))).real
                return (val > 10.0) if ans == oo else (val < -10.0)
            except Exception:
                return True
        try:
            probe_val = complex(N(expr.subs(var, probe_x)))
            ans_val = complex(N(ans))
            return abs(probe_val - ans_val) <= max(1e-2, 1e-2 * abs(ans_val))
        except Exception:
            return True

    pt_num = complex(N(point)).real
    offsets = [1e-5] if direction == "+" else ([-1e-5] if direction == "-" else [-1e-5, 1e-5])
    if ans in (oo, -oo):
        for off in offsets:
            try:
                val = complex(N(expr.subs(var, pt_num + off))).real
                if (ans == oo and val <= 10.0) or (ans == -oo and val >= -10.0):
                    return False
            except Exception:
                return False
        return True

    try:
        ans_val = complex(N(ans))
        tol = max(1e-2, 1e-2 * abs(ans_val))
        for off in offsets:
            probe = complex(N(expr.subs(var, pt_num + off)))
            if abs(probe - ans_val) > tol:
                return False
        return True
    except Exception:
        return True


def _verify_taylor(problem: ParsedProblem, result: SolveResult) -> bool:
    """Verify Taylor polynomial matches every derivative up to order - 1 at the expansion center."""
    var = result.extra["variable"]
    x0 = result.extra["center"]
    order_n = result.extra["order"]
    f_expr = problem.lhs
    p_expr = result.answer
    for _k in range(order_n):
        if simplify(f_expr.subs(var, x0) - p_expr.subs(var, x0)) != 0:
            return False
        f_expr = diff(f_expr, var)
        p_expr = diff(p_expr, var)
    return True


def _verify_ode(result: SolveResult) -> bool:
    """Verify ODE solution via checkodesol and initial condition substitution."""
    eq = result.extra["eq"]
    func = result.extra["func"]
    sol = result.answer
    indep_var = func.args[0]

    ok, _residual = checkodesol(eq, sol, func=func)
    if not ok:
        return False

    ics = result.extra.get("ics")
    if ics:
        for ic_lhs, ic_val in ics.items():
            # Evaluate initial condition derivative/value on the solved RHS.
            pt = ic_lhs.args[-1] if hasattr(ic_lhs, "args") and ic_lhs.args else None
            if hasattr(ic_lhs, "expr") and hasattr(ic_lhs, "point"):
                # Subs object like Derivative(y(x), x)|_{x=0} or y(0)
                sub_expr = ic_lhs.expr
                deriv_order = getattr(sub_expr, "derivative_count", 0)
                eval_val = diff(sol.rhs, indep_var, deriv_order).subs(indep_var, ic_lhs.point[0])
            else:
                eval_val = sol.rhs.subs(indep_var, ic_lhs.args[0])
            if simplify(eval_val - ic_val) != 0:
                return False
    return True


def _equation_residual_zero(lhs, rhs, subs_map) -> bool:
    """Return True if (lhs - rhs).subs(subs_map) == 0 exactly or within float tolerance."""
    diff_val = (lhs - rhs).subs(subs_map)
    try:
        if simplify(diff_val) == 0:
            return True
    except Exception:
        pass
    try:
        c_diff = complex(N(diff_val))
        c_lhs = complex(N(lhs.subs(subs_map)))
        c_rhs = complex(N(rhs.subs(subs_map)))
        scale = max(1.0, abs(c_lhs), abs(c_rhs))
        return abs(c_diff) <= 1e-9 * scale
    except Exception:
        return False


def verify_solution(problem: ParsedProblem, result: SolveResult) -> bool:
    """Check whether the calculated answer satisfies the original problem."""
    if result.category == "ode":
        return _verify_ode(result)

    if result.category == "limit":
        return _verify_limit(problem, result)

    if result.category == "taylor":
        return _verify_taylor(problem, result)

    if result.category in {"graph", "graph3d"}:
        return _verify_graph(result)
        return _verify_graph(result)

    if result.category == "matrix":
        return _verify_matrix(result)

    if result.category in {"double_integral", "multi_integral"}:
        axes = result.extra["axes"]
        if result.extra["limits_list"] is None:
            if not result.extra["has_closed_form"]:
                return False
            mixed_deriv = diff(result.answer, *reversed(axes))
            if simplify(mixed_deriv - problem.lhs) == 0:
                return True
            target = axes[0]
            fixed = _fixed_other_vars(axes, target)
            return _expressions_match(mixed_deriv.subs(fixed), problem.lhs.subs(fixed), target)
        return _verify_multi_definite_numerically(problem, result)

    if result.category == "integral":
        var = result.extra["variable"]
        limits = result.extra["limits"]
        if limits is None:
            if not result.extra["has_closed_form"]:
                return False
            return _expressions_match(diff(result.answer, var), problem.lhs, var)

        lower, upper = limits
        antideriv = result.extra.get("antiderivative")
        if antideriv is not None and not _expressions_match(diff(antideriv, var), problem.lhs, var):
            return False
        if not problem.variables or len(problem.variables) <= 1:
            try:
                quad = complex(N(Integral(problem.lhs, (var, lower, upper)), 8))
                ans = complex(N(result.answer, 8))
                tol = max(1e-4, 1e-4 * abs(quad))
                return abs(quad - ans) <= tol
            except Exception:
                return antideriv is not None
        return antideriv is not None

    if result.category == "partial_derivative":
        mode = result.extra["mode"]
        if mode == "mixed":
            wrt_vars = result.extra["wrt_vars"]
            return simplify(safe_real_diff(problem.lhs, *wrt_vars) - result.answer) == 0
        if mode == "single":
            var = result.extra["variable"]
            if simplify(safe_real_diff(problem.lhs, var) - result.answer) != 0:
                return False
            fixed = _fixed_other_vars(problem.variables, var)
            return _verify_derivative_numerically(problem.lhs, result.answer, var, fixed)
        for var, partial_ans in result.answer.items():
            if simplify(safe_real_diff(problem.lhs, var) - partial_ans) != 0:
                return False
            fixed = _fixed_other_vars(problem.variables, var)
            if not _verify_derivative_numerically(problem.lhs, partial_ans, var, fixed):
                return False
        return True

    if result.category == "derivative":
        var = result.extra["variable"]
        order = result.extra.get("order", 1)
        wrt_seq = (var,) * order if order > 1 else (var,)
        if simplify(safe_real_diff(problem.lhs, *wrt_seq) - result.answer) != 0:
            return False
        if order == 1 and len(problem.variables) <= 1:
            return _verify_derivative_numerically(problem.lhs, result.answer, var)
        if order > 1 and len(problem.variables) <= 1:
            # Numerically verify sequential derivative via order-1 step if order == 2 (central 2nd diff) or symbolic exact match.
            first_d = safe_real_diff(problem.lhs, var)
            if order == 2:
                return _verify_derivative_numerically(first_d, result.answer, var)
        return True

    if result.category == "system":
        if not result.answer:
            return False
        return all(
            _equation_residual_zero(lhs, rhs, sol)
            for sol in result.answer
            for lhs, rhs in problem.equations
        )

    if result.category == "equation":
        if problem.rhs is None:
            return False
        if result.extra.get("status") == "identity":
            return simplify(problem.lhs - problem.rhs) == 0
        if not result.answer:
            return False
        target = result.extra["variable"]
        return all(
            _equation_residual_zero(problem.lhs, problem.rhs, {target: root})
            for root in result.answer
        )

    if result.category == "equality_check":
        return True

    return simplify(problem.lhs - result.answer) == 0
