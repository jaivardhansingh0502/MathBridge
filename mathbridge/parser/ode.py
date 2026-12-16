"""Safe ODE parsing: y', y'', dy/dx, d^2y/dx^2, d2y/dx2, y(x) and initial conditions.

Derivative notation is recognised by an explicit lexical grammar and turned into placeholder
SYMBOL tokens whose names contain a prime (e.g. ``y''``). Users can never produce such names:
the tokenizer rejects ``'``. The rest of the text is tokenized by the safe tokenizer, the token
sequence is parsed by the safe Pratt parser and built by the allowlisted builder, and only
then are the placeholders replaced with ``Derivative(y(x), (x, n))`` using SymPy's
``xreplace``. Nothing is evaluated or solved here.

Standalone: the application does not use this module yet (Task 02B-2, step 2).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from sympy import Derivative, Expr, Function, Rational, Symbol, nan, oo, zoo

from mathbridge.parser import grammar as g
from mathbridge.parser.builder import build, parse_safe_expression
from mathbridge.parser.limits import (
    DEFAULT_LIMITS,
    LimitExceededError,
    ParserLimits,
    check_constant_sizes,
    check_input_length,
    check_limits_object,
)
from mathbridge.parser.tokenizer import (
    CONSTANT_NAMES,
    END,
    LPAREN,
    RPAREN,
    SYMBOL,
    AmbiguousNotationError,
    MathSyntaxError,
    Token,
    tokenize,
)

# Provisional limits (need team approval).
MAX_ODE_ORDER = 10
MAX_INITIAL_CONDITIONS = 10

_PRIMES = frozenset("'′")
_NUMBER_RE = re.compile(r"([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?")  # same as the tokenizer
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
# dy/dx, d^2y/dx^2, d2y/dx2 (orders: at most 3 digits; plain digits must touch the letter).
_LEIBNIZ_RE = re.compile(
    r"d(?:[ \t]*\^[ \t]*([0-9]{1,3})|([0-9]{1,3}))?[ \t]*([A-Za-z])"
    r"[ \t]*/[ \t]*"
    r"d[ \t]*([A-Za-z])(?:[ \t]*\^[ \t]*([0-9]{1,3})|([0-9]{1,3}))?"
    r"(?![A-Za-z0-9_])"
)
_LOOKS_LIKE_ODE_RE = re.compile(
    r"(?<![A-Za-z_])[A-Za-z]['′]|(?<![A-Za-z_])d(?:[ \t]*\^?[ \t]*[0-9]{1,3})?[ \t]*[A-Za-z][ \t]*/[ \t]*d"
)
_IC_HEAD_RE = re.compile(r"[ \t]*([A-Za-z])((?:['′])*)[ \t]*\(")


@dataclass(frozen=True, slots=True)
class InitialCondition:
    """``y^(order)(point) = value``; order 0 means y(point) = value."""

    order: int
    point: Expr
    value: Expr


@dataclass(frozen=True, slots=True)
class SafeODE:
    """A parsed ODE ``lhs = rhs`` in the unknown ``function`` = y(x)."""

    lhs: Expr
    rhs: Expr
    function: Expr  # applied function, e.g. y(x)
    variable: Symbol  # independent variable, e.g. x
    order: int
    initial_conditions: tuple[InitialCondition, ...] = ()


@dataclass(frozen=True, slots=True)
class _Derivative:
    name: str  # dependent function letter
    order: int
    variable: str | None  # independent variable letter (Leibniz notation only)
    position: int


def looks_like_ode(text: str) -> bool:
    """Cheap check used for routing 'solve ...': does the text contain y' or dy/dx notation?"""
    return isinstance(text, str) and _LOOKS_LIKE_ODE_RE.search(str.__str__(text)) is not None


# ---------------------------------------------------------------------------
# Lexing
# ---------------------------------------------------------------------------

def _order(top: str | None, bottom: str | None) -> int:
    if top != bottom:
        raise MathSyntaxError("The derivative order must match, e.g. d^2y/dx^2")
    return int(top) if top is not None else 1


def _check_order(order: int) -> int:
    if order < 1:
        raise MathSyntaxError("The derivative order must be at least 1")
    if order > MAX_ODE_ORDER:
        raise LimitExceededError("max_ode_order", f"The derivative order must be 1 to {MAX_ODE_ORDER}")
    return order


def _check_letter(letter: str, role: str) -> None:
    if letter in CONSTANT_NAMES:
        raise MathSyntaxError(f"'{letter}' is a constant and cannot be the {role}")


def _scan(text: str) -> list[tuple[str, int] | _Derivative]:
    """Split text into plain (chunk, start) pieces and derivative notations; words and numbers stay whole."""
    pieces: list[tuple[str, int] | _Derivative] = []
    index, chunk_start, length = 0, 0, len(text)
    while index < length:
        char = text[index]
        if char.isascii() and char.isdigit() or (char == "." and index + 1 < length and text[index + 1].isdigit()):
            index = _NUMBER_RE.match(text, index).end()
            continue
        if not (char.isascii() and char.isalpha()):
            index += 1
            continue
        leibniz = _LEIBNIZ_RE.match(text, index)
        if leibniz is not None:
            top_hat, top_plain, name, variable, bottom_hat, bottom_plain = leibniz.groups()
            order = _check_order(_order(top_hat or top_plain, bottom_hat or bottom_plain))
            _check_letter(name, "unknown function")
            _check_letter(variable, "independent variable")
            pieces.append((text[chunk_start:index], chunk_start))
            pieces.append(_Derivative(name, order, variable, index))
            index = chunk_start = leibniz.end()
            continue
        word_end = _WORD_RE.match(text, index).end()
        if word_end < length and text[word_end] in _PRIMES:
            word = text[index:word_end]
            if len(word) != 1:
                raise AmbiguousNotationError(
                    f"'{word}' followed by a prime is ambiguous; use a one-letter function and '*', e.g. x*y'",
                    index,
                )
            _check_letter(word, "unknown function")
            primes_end = word_end
            while primes_end < length and text[primes_end] in _PRIMES:
                primes_end += 1
            pieces.append((text[chunk_start:index], chunk_start))
            pieces.append(_Derivative(word, _check_order(primes_end - word_end), None, index))
            index = chunk_start = primes_end
            continue
        index = word_end
    pieces.append((text[chunk_start:], chunk_start))
    return pieces


def _names_of(symbols) -> str:
    return ", ".join(sorted(s.name for s in symbols))


def _placeholder(name: str, order: int) -> str:
    return name + "'" * order


def _tokens(pieces: list[tuple[str, int] | _Derivative], offset: int, limits: ParserLimits) -> list[Token]:
    tokens: list[Token] = []
    for piece in pieces:
        if isinstance(piece, _Derivative):
            tokens.append(Token(SYMBOL, _placeholder(piece.name, piece.order), offset + piece.position))
            continue
        chunk, start = piece
        if chunk.strip(" \t"):
            for token in tokenize(chunk, limits)[:-1]:
                tokens.append(Token(token.kind, token.text, offset + start + token.position))
    return tokens


# ---------------------------------------------------------------------------
# Splitting into the equation and initial conditions
# ---------------------------------------------------------------------------

def _segments(text: str) -> list[tuple[str, int]]:
    """Split at depth-0 ',' or ';' into (segment, start offset)."""
    parts, depth, start = [], 0, 0
    for index, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                raise MathSyntaxError("Unmatched ')'", index)
        elif char in ",;" and depth == 0:
            parts.append((text[start:index], start))
            start = index + 1
    if depth != 0:
        raise MathSyntaxError("Unclosed '('")
    parts.append((text[start:], start))
    return parts


def _initial_condition(text: str, name: str) -> tuple[int, str, str]:
    """Split 'y''(0) = 1' into (order, point text, value text) without parsing any maths."""
    head = _IC_HEAD_RE.match(text)
    if head is None or head.group(1) != name:
        raise MathSyntaxError(f"Write initial conditions as {name}(0) = 1 or {name}'(0) = 0")
    depth, close = 1, None
    for index in range(head.end(), len(text)):
        if text[index] == "(":
            depth += 1
        elif text[index] == ")":
            depth -= 1
            if depth == 0:
                close = index
                break
    if close is None:
        raise MathSyntaxError("Unclosed '(' in an initial condition")
    rest = text[close + 1:].lstrip(" \t")
    if not rest.startswith("="):
        raise MathSyntaxError(f"Write initial conditions as {name}(0) = 1 or {name}'(0) = 0")
    order = len(head.group(2))
    if order > MAX_ODE_ORDER:
        raise LimitExceededError("max_ode_order", f"The derivative order must be 1 to {MAX_ODE_ORDER}")
    return order, text[head.end():close], rest[1:]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def parse_safe_ode(text: str, limits: ParserLimits = DEFAULT_LIMITS) -> SafeODE:
    """Safely parse an untrusted ODE such as "y'' + y = 0, y(0) = 1, y'(0) = 0"."""
    check_limits_object(limits)
    if not isinstance(text, str):
        raise MathSyntaxError("Input must be text.")
    text = str.__str__(text)  # plain str copy
    check_input_length(text, limits)
    if not text.strip(" \t"):
        raise MathSyntaxError("Please enter a differential equation.")

    segments = _segments(text)
    equation_text, equation_offset = segments[0]
    if len(segments) - 1 > MAX_INITIAL_CONDITIONS:
        raise LimitExceededError(
            "max_initial_conditions", f"At most {MAX_INITIAL_CONDITIONS} initial conditions are allowed"
        )

    pieces = _scan(equation_text)
    derivatives = [p for p in pieces if isinstance(p, _Derivative)]
    names = {d.name for d in derivatives}
    if not names:
        raise MathSyntaxError("An ODE needs a derivative such as y', y'' or dy/dx")
    if len(names) > 1:
        raise AmbiguousNotationError("Only one unknown function is supported (e.g. only y)")
    name = names.pop()
    placeholders = {_placeholder(name, d.order) for d in derivatives}
    stated = {d.variable for d in derivatives if d.variable is not None}

    # 'y(x)' and "y'(x)" mean the function applied to the independent variable: drop '(x)'.
    raw = _tokens(pieces, equation_offset, limits)
    tokens: list[Token] = []
    index = 0
    while index < len(raw):
        token = raw[index]
        tokens.append(token)
        index += 1
        if token.kind == SYMBOL and (token.text == name or token.text in placeholders):
            if index < len(raw) and raw[index].kind == LPAREN:
                window = raw[index:index + 3]
                if (
                    len(window) == 3 and window[0].kind == LPAREN and window[1].kind == SYMBOL
                    and window[2].kind == RPAREN and window[1].text != name and "'" not in window[1].text
                ):
                    stated.add(window[1].text)
                    index += 3
                else:
                    raise AmbiguousNotationError(
                        f"Inside the equation write {name} or {name}(x); use '*' for multiplication",
                        token.position,
                    )
    tokens.append(Token(END, "", equation_offset + len(equation_text)))

    lhs_node, rhs_node = g.parse_equation_tokens(tuple(tokens), limits)
    check_constant_sizes(lhs_node, limits)
    check_constant_sizes(rhs_node, limits)
    lhs, rhs = build(lhs_node, limits), build(rhs_node, limits)

    if len(stated) > 1:
        raise AmbiguousNotationError("Use one independent variable (e.g. only x)")
    inferred = not stated
    if stated:
        variable_name = stated.pop()
    else:
        others = {s.name for s in (lhs.free_symbols | rhs.free_symbols)} - {name} - placeholders
        if {"x", "t"} <= others:
            raise AmbiguousNotationError(f"Both x and t appear; write {name}(x) or {name}(t), or d{name}/dx or d{name}/dt")
        variable_name = "t" if "t" in others else "x"
    if variable_name == name:
        raise AmbiguousNotationError("The function and the independent variable must be different letters")
    _check_letter(variable_name, "independent variable")

    variable = Symbol(variable_name)
    function = Function(name)(variable)
    replacements = {Symbol(name): function}
    for placeholder in placeholders:
        replacements[Symbol(placeholder)] = Derivative(function, (variable, len(placeholder) - len(name)))
    lhs, rhs = lhs.xreplace(replacements), rhs.xreplace(replacements)
    order = max(len(p) - len(name) for p in placeholders)

    conditions: list[InitialCondition] = []
    seen = set()
    forbidden = {Symbol(name), variable}
    if inferred:  # the variable was not written down: x or t in a condition would be unclear
        forbidden |= {Symbol("x"), Symbol("t")}
    for segment, _ in segments[1:]:
        ic_order, point_text, value_text = _initial_condition(segment, name)
        if ic_order >= order:
            raise MathSyntaxError(f"An initial condition of an order-{order} ODE may use at most {order - 1} primes")
        point = parse_safe_expression(point_text, limits)
        value = parse_safe_expression(value_text, limits)
        if (point.free_symbols | value.free_symbols) & forbidden:
            raise AmbiguousNotationError(
                f"Initial conditions must not contain {_names_of(forbidden)}; write {name}({variable_name}) "
                f"or d{name}/d{variable_name} in the equation if {variable_name} is meant"
            )
        if any(part.has(oo, -oo, zoo, nan) for part in (point, value)):
            raise MathSyntaxError("Initial conditions need finite values")
        key = (ic_order, Rational(point) if point.is_Number else point)  # y(0) and y(0.0) are the same
        if key in seen:
            raise MathSyntaxError("The same initial condition is given twice")
        seen.add(key)
        conditions.append(InitialCondition(ic_order, point, value))

    return SafeODE(lhs, rhs, function, variable, order, tuple(conditions))
