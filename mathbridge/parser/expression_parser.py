"""Parse typed mathematical expressions and equations into SymPy objects."""

import re
from dataclasses import dataclass
from typing import Any, Optional

from sympy import E, Expr, N, Pow, Symbol, acos, asin, atan, csc, nan, oo, pi, zoo
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    split_symbols,
    standard_transformations,
)

TRANSFORMATIONS = standard_transformations + (
    split_symbols,
    implicit_multiplication_application,
    convert_xor,
)
LOCAL_DICT = {
    "e": E,
    "pi": pi,
    "oo": oo,
    "inf": oo,
    "cosec": csc,
    "arcsin": asin,
    "arccos": acos,
    "arctan": atan,
}


@dataclass(frozen=True)
class ParsedProblem:
    """Structured representation of a typed math problem."""

    raw_input: str
    lhs: Expr
    rhs: Optional[Expr]
    equations: list[tuple[Expr, Expr]]
    variables: list[Symbol]
    has_equals: bool
    has_power: bool
    has_square: bool
    operation: str = "auto"
    target_var: Optional[Symbol] = None
    wrt_vars: tuple[Symbol, ...] = ()
    limits: Optional[tuple[Expr, Expr]] = None
    double_limits: Optional[
        tuple[tuple[Optional[Symbol], Expr, Expr], tuple[Optional[Symbol], Expr, Expr]]
    ] = None
    multi_limits: Optional[tuple[tuple[Optional[Symbol], Expr, Expr], ...]] = None
    integral_order: int = 1
    matrix_op: Optional[str] = None
    matrix_rhs: Any = None
    graph_exprs: tuple[Expr, ...] = ()
    graph_bounds: tuple[float, float] = (-10.0, 10.0)
    graph_bounds_explicit: bool = False


_POWER_FUNCTIONS = (
    "arcsin|arccos|arctan|cosec|sinh|cosh|tanh|"
    "asin|acos|atan|sin|cos|tan|sec|csc|cot|ln|log"
)
_FUNC_POWER_RE = re.compile(
    rf"\b({_POWER_FUNCTIONS})\s*(?:\^|\*\*)\s*(-?\d+|\([^)]+\))\s*\("
)


def _rewrite_function_powers(text: str) -> str:
    """Rewrite notation like sec^2(x) or sin^2(2x+1) into (sec(x))^(2)."""
    while True:
        match = _FUNC_POWER_RE.search(text)
        if not match:
            return text
        func_name, exp_text = match.group(1), match.group(2)
        arg_start = match.end()
        depth = 1
        idx = arg_start
        while idx < len(text) and depth > 0:
            if text[idx] == "(":
                depth += 1
            elif text[idx] == ")":
                depth -= 1
            idx += 1
        if depth != 0:
            return text
        arg_body = text[arg_start : idx - 1]
        exp_clean = exp_text[1:-1] if exp_text.startswith("(") and exp_text.endswith(")") else exp_text
        replacement = f"({func_name}({arg_body}))^({exp_clean})"
        text = text[: match.start()] + replacement + text[idx:]


_INVALID_WORDS = {"undefined", "null", "none", "nan", "error"}


def _parse_side(text: str, evaluate: bool = True) -> Expr:
    """Parse one side of a math expression or equation into a SymPy Expr."""
    cleaned = _rewrite_function_powers(text.strip())
    if not cleaned:
        raise ValueError("Expression side cannot be empty.")
    if cleaned.lower() in _INVALID_WORDS:
        raise ValueError(f"Invalid mathematical expression: '{cleaned}'.")
    try:
        expr = parse_expr(
            cleaned,
            local_dict=LOCAL_DICT,
            transformations=TRANSFORMATIONS,
            evaluate=evaluate,
        )
    except Exception as exc:
        raise ValueError(f"Could not understand math syntax: '{cleaned}'") from exc

    if not isinstance(expr, Expr):
        raise ValueError(f"Unsupported math expression: '{cleaned}'")
    if expr.has(zoo, nan):
        raise ValueError("Division by zero or undefined expression.")
    return expr


def _contains_square(expr: Expr) -> bool:
    """Return True if an unevaluated expression contains a power of 2."""
    return any(
        isinstance(atom, Pow) and atom.exp == 2
        for atom in expr.atoms(Pow)
    )


def _split_top_level(text: str) -> list[str]:
    """Split multiple equations on ',' or ';' outside parentheses."""
    parts: list[str] = []
    current: list[str] = []
    depth = 0
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}" and depth > 0:
            depth -= 1
        elif ch in ",;" and depth == 0:
            parts.append("".join(current).strip())
            current = []
            continue
        current.append(ch)
    parts.append("".join(current).strip())
    return [part for part in parts if part]


def _parse_equation(chunk: str) -> tuple[Expr, Expr, list[Expr]]:
    """Parse a single 'lhs = rhs' string into evaluated and raw sides."""
    parts = chunk.split("=")
    if len(parts) != 2:
        raise ValueError("Only one '=' sign is allowed in each equation.")
    lhs = _parse_side(parts[0])
    rhs = _parse_side(parts[1])
    raw_sides = [_parse_side(parts[0], evaluate=False), _parse_side(parts[1], evaluate=False)]
    return lhs, rhs, raw_sides


def _parse_wrt_clause(body: str) -> tuple[str, tuple[Symbol, ...]]:
    """Split optional trailing 'wrt x' or 'wrt x, y' from a calculus expression."""
    wrt_match = re.match(
        r"^(.+?)\s+(?:wrt|with\s+respect\s+to)\s+([a-zA-Z](?:\s*,\s*[a-zA-Z])*)$",
        body,
        flags=re.IGNORECASE,
    )
    if not wrt_match:
        return body, ()
    vars_list = tuple(Symbol(v.strip()) for v in wrt_match.group(2).split(","))
    return wrt_match.group(1).strip(), vars_list


def _parse_single_bound(bound_text: str) -> tuple[Optional[Symbol], Expr, Expr]:
    """Parse 'x = 0 to y' or '0 to 2' into (optional_var, lower, upper)."""
    named = re.match(
        r"^([a-zA-Z])\s*=\s*(.+?)\s+to\s+(.+)$",
        bound_text.strip(),
        flags=re.IGNORECASE,
    )
    if named:
        return (
            Symbol(named.group(1)),
            _parse_side(named.group(2)),
            _parse_side(named.group(3)),
        )
    plain = re.match(r"^(.+?)\s+to\s+(.+)$", bound_text.strip(), flags=re.IGNORECASE)
    if not plain:
        raise ValueError(
            "Double integral bounds must use '<lower> to <upper>' (e.g. 'from x = 0 to 2, y = 0 to 3')."
        )
    return None, _parse_side(plain.group(1)), _parse_side(plain.group(2))


def _split_multi_bounds(bounds_text: str) -> list[str]:
    """Split 2 or more integral bound clauses on ',' (or 'and' for 2 bounds) outside parens."""
    comma_parts = _split_top_level(bounds_text)
    if len(comma_parts) >= 2:
        return comma_parts
    and_parts = re.split(r"\s+and\s+", bounds_text.strip(), flags=re.IGNORECASE)
    if len(and_parts) == 2:
        return [p.strip() for p in and_parts]
    raise ValueError(
        "Multiple integral requires at least 2 bound pairs (e.g. 'from x = 0 to 1, y = 0 to 2, z = 0 to 3')."
    )


def _extract_multi_integral(
    body: str,
    default_order: int = 2,
) -> tuple[
    str,
    tuple[Symbol, ...],
    Optional[tuple[tuple[Optional[Symbol], Expr, Expr], ...]],
    int,
]:
    """Parse integrand, optional 'wrt ...' or 'dx dy ...', and optional N-D bounds."""
    expr_body, wrt_vars = _parse_wrt_clause(body)
    multi_bounds: Optional[tuple[tuple[Optional[Symbol], Expr, Expr], ...]] = None

    from_match = re.match(r"^(.+?)\s+from\s+(.+)$", expr_body, flags=re.IGNORECASE)
    if from_match:
        expr_body = from_match.group(1).strip()
        raw_pairs = _split_multi_bounds(from_match.group(2))
        if default_order >= 3 and len(raw_pairs) != default_order and len(raw_pairs) < 2:
            raise ValueError(f"Expected {default_order} bound pairs for {default_order}-fold integral.")
        multi_bounds = tuple(_parse_single_bound(pair) for pair in raw_pairs)

    diffs_match = re.match(r"^(.+?)\s+((?:d[a-zA-Z]\s+)+d[a-zA-Z])$", expr_body)
    if diffs_match:
        expr_body = diffs_match.group(1).strip()
        diff_vars = tuple(Symbol(tok[1:]) for tok in diffs_match.group(2).split())
        if not wrt_vars:
            wrt_vars = diff_vars

    order = max(
        default_order,
        len(wrt_vars),
        len(multi_bounds) if multi_bounds is not None else 0,
    )
    if multi_bounds is not None and len(multi_bounds) != order:
        raise ValueError(
            f"Expected {order} bound pairs to match {order} integration variables, got {len(multi_bounds)}."
        )
    return expr_body, wrt_vars, multi_bounds, order


def _extract_integral(body: str) -> tuple[str, tuple[Symbol, ...], Optional[tuple[Expr, Expr]]]:
    """Parse optional bounds ('from a to b'), 'wrt var', and trailing 'dx' for integrals."""
    expr_body, wrt_vars = _parse_wrt_clause(body)
    bounds: Optional[tuple[Expr, Expr]] = None

    bounds_match = re.match(
        r"^(.+?)\s+from\s+(.+?)\s+to\s+(.+)$",
        expr_body,
        flags=re.IGNORECASE,
    )
    if bounds_match:
        expr_body = bounds_match.group(1).strip()
        lower = _parse_side(bounds_match.group(2).strip())
        upper = _parse_side(bounds_match.group(3).strip())
        bounds = (lower, upper)
    elif re.search(r"\s+from\s+", expr_body, flags=re.IGNORECASE):
        raise ValueError("Definite integral requires both bounds: 'from <lower> to <upper>'.")

    dx_match = re.match(r"^(.+?)\s+d([a-zA-Z])$", expr_body)
    if dx_match:
        expr_body = dx_match.group(1).strip()
        if not wrt_vars:
            wrt_vars = (Symbol(dx_match.group(2)),)

    return expr_body, wrt_vars, bounds


def _extract_command(
    text: str,
) -> tuple[
    str,
    str,
    tuple[Symbol, ...],
    Optional[tuple[Expr, Expr]],
    Optional[tuple[tuple[Optional[Symbol], Expr, Expr], ...]],
    int,
]:
    """Detect calculus prefixes including double/triple/multi_integrate, integrate, diff, and partial."""
    multi_prefixes = (
        (r"^(?:quadruple\s+integrate|quadruple\s+integral\s+of|quadruple\s+integral|iiiint)\s+(.+)$", "multi_integrate", 4),
        (r"^(?:triple\s+integrate|triple\s+integral\s+of|triple\s+integral|iiint)\s+(.+)$", "multi_integrate", 3),
        (r"^(?:multiple\s+integrate|multiple\s+integral\s+of|multiple\s+integral)\s+(.+)$", "multi_integrate", 2),
        (r"^(?:double\s+integrate|double\s+integral\s+of|double\s+integral|iint)\s+(.+)$", "double_integrate", 2),
    )
    for pattern, op_name, default_order in multi_prefixes:
        matched = re.match(pattern, text, flags=re.IGNORECASE)
        if matched:
            expr_body, wrt_vars, multi_bounds, order = _extract_multi_integral(
                matched.group(1).strip(), default_order=default_order
            )
            final_op = "double_integrate" if order == 2 and op_name == "double_integrate" else op_name
            return final_op, expr_body, wrt_vars, None, multi_bounds, order

    int_prefix = re.match(
        r"^(?:integrate|integral\s+of|integral|int)\s+(.+)$",
        text,
        flags=re.IGNORECASE,
    )
    if int_prefix:
        raw_int_body = int_prefix.group(1).strip()
        has_multi_diffs = bool(re.search(r"\s+(?:d[a-zA-Z]\s+)+d[a-zA-Z]$", raw_int_body))
        has_multi_wrt = bool(
            re.search(
                r"\s+(?:wrt|with\s+respect\s+to)\s+[a-zA-Z](?:\s*,\s*[a-zA-Z])+$",
                raw_int_body,
                flags=re.IGNORECASE,
            )
        )
        has_multi_from = bool(
            re.search(r"\s+from\s+.+?,", raw_int_body, flags=re.IGNORECASE)
        )
        if has_multi_diffs or has_multi_wrt or has_multi_from:
            expr_body, wrt_vars, multi_bounds, order = _extract_multi_integral(
                raw_int_body, default_order=2
            )
            op_name = "double_integrate" if order == 2 else "multi_integrate"
            return op_name, expr_body, wrt_vars, None, multi_bounds, order
        expr_body, wrt_vars, bounds = _extract_integral(raw_int_body)
        return "integrate", expr_body, wrt_vars, bounds, None, 1

    partial_frac = re.match(
        r"^(?:∂\s*/\s*∂|del\s*/\s*del)\s*([a-zA-Z])\s+(.+)$",
        text,
        flags=re.IGNORECASE,
    )
    if partial_frac:
        return (
            "partial",
            partial_frac.group(2).strip(),
            (Symbol(partial_frac.group(1)),),
            None,
            None,
            1,
        )

    partial_prefix = re.match(
        r"^(?:partial\s+differentiation\s+of|partial\s+derivative\s+of|partial\s+diff|partial)\s+(.+)$",
        text,
        flags=re.IGNORECASE,
    )
    if partial_prefix:
        expr_body, wrt_vars = _parse_wrt_clause(partial_prefix.group(1).strip())
        return "partial", expr_body, wrt_vars, None, None, 1

    d_prefix = re.match(r"^d\s*/\s*d([a-zA-Z])\s+(.+)$", text, flags=re.IGNORECASE)
    if d_prefix:
        return "diff", d_prefix.group(2).strip(), (Symbol(d_prefix.group(1)),), None, None, 1

    diff_prefix = re.match(
        r"^(?:differentiate|derivative\s+of|derivative|diff)\s+(.+)$",
        text,
        flags=re.IGNORECASE,
    )
    if diff_prefix:
        expr_body, wrt_vars = _parse_wrt_clause(diff_prefix.group(1).strip())
        return "diff", expr_body, wrt_vars, None, None, 1

    return "auto", text, (), None, None, 1


def _parse_graph_command(text: str) -> ParsedProblem | None:
    """Parse 'plot ...', 'graph ...', or 'draw ...' with optional 'from a to b'."""
    graph_match = re.match(r"^(?:plot|graph|draw)\s+(.+)$", text.strip(), flags=re.IGNORECASE)
    if not graph_match:
        return None

    body = graph_match.group(1).strip()
    x_min, x_max = -10.0, 10.0
    bounds_match = re.match(r"^(.+?)\s+from\s+(.+?)\s+to\s+(.+)$", body, flags=re.IGNORECASE)
    if bounds_match:
        body = bounds_match.group(1).strip()
        try:
            x_min = float(complex(N(_parse_side(bounds_match.group(2)))).real)
            x_max = float(complex(N(_parse_side(bounds_match.group(3)))).real)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("Graph bounds must be real numbers (e.g. 'from -5 to 5').") from exc
    elif re.search(r"\s+from\s+", body, flags=re.IGNORECASE):
        raise ValueError("Graph range requires both bounds: 'from <min> to <max>'.")

    if x_min >= x_max:
        raise ValueError(f"Graph lower bound ({x_min}) must be less than upper bound ({x_max}).")

    raw_curves = _split_top_level(body)
    parsed_curves: list[Expr] = []
    all_symbols: set[Symbol] = set()
    for curve in raw_curves:
        cleaned = re.sub(r"^(?:y|f\s*\(\s*[a-zA-Z]\s*\))\s*=\s*", "", curve.strip())
        if "=" in cleaned:
            raise ValueError("2D function graphing expects 'y = <expr>' or '<expr>' (not general equations).")
        expr = _parse_side(cleaned)
        parsed_curves.append(expr)
        all_symbols |= set(expr.free_symbols)

    if len(all_symbols) > 1:
        raise ValueError(
            "2D graphing supports single-variable expressions (e.g. 'plot sin(x)' or 'plot y = x^2 - 4')."
        )

    symbols = sorted(all_symbols, key=lambda sym: sym.name)
    return ParsedProblem(
        raw_input=text,
        lhs=parsed_curves[0],
        rhs=None,
        equations=[],
        variables=symbols,
        has_equals=False,
        has_power=any(expr.has(Pow) for expr in parsed_curves),
        has_square=False,
        operation="graph",
        graph_exprs=tuple(parsed_curves),
        graph_bounds=(x_min, x_max),
        graph_bounds_explicit=bool(bounds_match),
    )


def parse_math_input(raw_input: str) -> ParsedProblem:
    """Parse an expression, graph/matrix/calculus command, single equation, or system."""
    text = raw_input.strip()
    if not text:
        raise ValueError("Please enter a mathematical expression or equation.")

    graph_problem = _parse_graph_command(text)
    if graph_problem is not None:
        return graph_problem

    from mathbridge.parser.matrix_parser import looks_like_matrix_input, parse_matrix_command

    if looks_like_matrix_input(text):
        matrix_op, matrix_lhs, matrix_rhs = parse_matrix_command(text)
        all_syms = set(matrix_lhs.free_symbols)
        if matrix_rhs is not None:
            all_syms |= set(matrix_rhs[1].free_symbols)
        symbols = sorted(all_syms, key=lambda sym: sym.name)
        return ParsedProblem(
            raw_input=raw_input,
            lhs=matrix_lhs,
            rhs=None,
            equations=[],
            variables=symbols,
            has_equals=matrix_op == "solve_linear",
            has_power=False,
            has_square=False,
            operation="matrix",
            matrix_op=matrix_op,
            matrix_rhs=matrix_rhs,
        )

    operation, body, wrt_vars, limits, multi_limits, order = _extract_command(text)
    if operation in {"diff", "partial", "integrate", "double_integrate", "multi_integrate"}:
        if "=" in body:
            labels = {
                "diff": "Differentiation",
                "partial": "Partial differentiation",
                "integrate": "Integration",
                "double_integrate": "Double integration",
                "multi_integrate": "Multiple integration",
            }
            raise ValueError(f"{labels[operation]} expects an expression, not an '=' equation.")
        lhs = _parse_side(body)
        raw_expr = _parse_side(body, evaluate=False)
        symbols = sorted(lhs.free_symbols, key=lambda sym: sym.name)
        double_limits = (
            (multi_limits[0], multi_limits[1])
            if multi_limits is not None and len(multi_limits) == 2
            else None
        )
        return ParsedProblem(
            raw_input=raw_input,
            lhs=lhs,
            rhs=None,
            equations=[],
            variables=symbols,
            has_equals=False,
            has_power=raw_expr.has(Pow),
            has_square=_contains_square(raw_expr),
            operation=operation,
            target_var=wrt_vars[0] if len(wrt_vars) == 1 else None,
            wrt_vars=wrt_vars,
            limits=limits,
            double_limits=double_limits,
            multi_limits=multi_limits,
            integral_order=order,
        )

    chunks = _split_top_level(text)
    if len(chunks) > 1:
        equations: list[tuple[Expr, Expr]] = []
        raw_exprs: list[Expr] = []
        all_exprs: list[Expr] = []
        for chunk in chunks:
            if "=" not in chunk:
                raise ValueError(
                    "When entering multiple parts separated by ',', each part must be an equation with '='."
                )
            lhs_side, rhs_side, raw_sides = _parse_equation(chunk)
            equations.append((lhs_side, rhs_side))
            raw_exprs.extend(raw_sides)
            all_exprs.extend([lhs_side, rhs_side])
        lhs, rhs = equations[0]
        has_equals = True
    elif "=" in text:
        lhs, rhs, raw_exprs = _parse_equation(text)
        equations = [(lhs, rhs)]
        has_equals = True
        all_exprs = [lhs, rhs]
    else:
        lhs = _parse_side(text)
        rhs = None
        equations = []
        raw_exprs = [_parse_side(text, evaluate=False)]
        has_equals = False
        all_exprs = [lhs]

    symbols = sorted(
        {sym for expr in all_exprs for sym in expr.free_symbols},
        key=lambda sym: sym.name,
    )
    has_power = any(expr.has(Pow) for expr in raw_exprs)
    has_square = any(_contains_square(expr) for expr in raw_exprs)

    return ParsedProblem(
        raw_input=raw_input,
        lhs=lhs,
        rhs=rhs,
        equations=equations,
        variables=symbols,
        has_equals=has_equals,
        has_power=has_power,
        has_square=has_square,
    )
