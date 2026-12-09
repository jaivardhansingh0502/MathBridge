"""Parse typed mathematical expressions and equations into SymPy objects."""

from dataclasses import dataclass
from typing import Optional

from sympy import Expr, Pow, Symbol
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)


@dataclass(frozen=True)
class ParsedProblem:
    """Structured representation of a typed math problem."""

    raw_input: str
    lhs: Expr
    rhs: Optional[Expr]
    variables: list[Symbol]
    has_equals: bool
    has_power: bool
    has_square: bool


def _parse_side(text: str, evaluate: bool = True) -> Expr:
    """Parse one side of a math expression or equation into a SymPy Expr."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Expression side cannot be empty.")
    try:
        expr = parse_expr(cleaned, transformations=TRANSFORMATIONS, evaluate=evaluate)
    except Exception as exc:
        raise ValueError(f"Could not understand math syntax: '{cleaned}'") from exc

    if not isinstance(expr, Expr):
        raise ValueError(f"Unsupported math expression: '{cleaned}'")
    return expr


def _contains_square(expr: Expr) -> bool:
    """Return True if an unevaluated expression contains a power of 2."""
    return any(
        isinstance(atom, Pow) and atom.exp == 2
        for atom in expr.atoms(Pow)
    )


def parse_math_input(raw_input: str) -> ParsedProblem:
    """Parse a typed equation (with '=') or expression (without '=')."""
    text = raw_input.strip()
    if not text:
        raise ValueError("Please enter a mathematical expression or equation.")

    if "=" in text:
        parts = text.split("=")
        if len(parts) != 2:
            raise ValueError("Only one '=' sign is allowed in an equation.")
        lhs = _parse_side(parts[0])
        rhs = _parse_side(parts[1])
        raw_exprs = [_parse_side(parts[0], evaluate=False), _parse_side(parts[1], evaluate=False)]
        has_equals = True
        all_exprs = [lhs, rhs]
    else:
        lhs = _parse_side(text)
        rhs = None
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
        variables=symbols,
        has_equals=has_equals,
        has_power=has_power,
        has_square=has_square,
    )
