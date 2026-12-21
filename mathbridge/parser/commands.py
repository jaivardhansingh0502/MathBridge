"""Safe command layer for solve / integrate / differentiate / partial / limit / ode.

A command such as ``integrate x^2 dx from 0 to 1`` is split into its parts with a small
allowlisted grammar (command words and clause keywords at bracket depth 0 only). Every
mathematical part is then parsed by the safe parser (``parse_safe_expression`` /
``parse_safe_equation``); nothing is evaluated or solved here. When the variable or the
structure is unclear, the input is rejected with a hint instead of guessed.

Indefinite multiple integrals (``double integrate x*y dx dy``, ``iiint f wrt x, y, z``,
``integrate f dx dy``) need explicit variables; they are kept in the written order, which is the
integration order from the innermost integral outwards. Their parts share one token budget.

Definite multiple integrals give one bound pair per variable, named (``from x = 0 to 1, y = 0 to x``)
or plain with explicit variables (``dx dy from 0 to y, 0 to 1``: pairs in the order of the variables).
Named bounds without explicit variables are ordered by their dependencies (`_integration_order`); an
explicit order is kept or rejected, never changed. Nothing is built until every part, the structure
and the order have been checked.

Standalone: the application does not use this module yet (Task 02B-2, steps 1 and 4B).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from types import MappingProxyType

from sympy import Expr, Symbol, oo

from mathbridge.parser.builder import check_expression_statically, parse_safe_equation, parse_safe_expression
from mathbridge.parser.limits import (
    DEFAULT_LIMITS,
    LimitExceededError,
    ParserLimits,
    UndefinedExpressionError,
    check_input_length,
    check_limits_object,
    check_token_count,
)
from mathbridge.parser.ode import SafeODE, looks_like_ode, parse_safe_ode
from mathbridge.parser.tokenizer import SYMBOL, AmbiguousNotationError, MathSyntaxError, Token, tokenize

# Provisional limits (need team approval), on top of ParserLimits.
MAX_EQUATIONS = 10
MAX_VARIABLES = 10
MAX_DERIVATIVE_ORDER = 10

OPERATIONS = frozenset({"solve", "integrate", "multi_integrate", "diff", "partial", "limit", "ode"})

# Command words (case-insensitive), longest alternatives first. A space or the end must follow.
_COMMAND_RE = re.compile(
    r"((?:double|triple|quadruple|multiple)[ \t]+(?:integrate|integral[ \t]+of|integral)|iiiint|iiint|iint"
    r"|solve[ \t]+ode|ode|dsolve|solve|integrate|integral[ \t]+of|integral|int|differentiate|derivative[ \t]+of|derivative|diff|limit|lim"
    r"|partial[ \t]+differentiation[ \t]+of|partial[ \t]+derivative[ \t]+of|partial[ \t]+diff|partial)"
    r"(?:[ \t]+|$)",
    re.IGNORECASE,
)
_COMMAND_OPERATION = MappingProxyType({
    "solve": "solve",
    "integrate": "integrate", "integral of": "integrate", "integral": "integrate", "int": "integrate",
    "differentiate": "diff", "derivative of": "diff", "derivative": "diff", "diff": "diff",
    "limit": "limit", "lim": "limit",
    "solve ode": "ode", "ode": "ode", "dsolve": "ode",
    "partial differentiation of": "partial", "partial derivative of": "partial", "partial diff": "partial",
    "partial": "partial",
})
# Multiple-integral command words: the first word fixes the number of integrals ("multiple": any, at least 2).
_MULTI_INTEGRAL_ORDER = MappingProxyType({
    "double": 2, "iint": 2, "triple": 3, "iiint": 3, "quadruple": 4, "iiiint": 4, "multiple": None,
})
_ORDER_NAMES = MappingProxyType({2: "double", 3: "triple", 4: "quadruple"})
_EXAMPLE_VARIABLES = "xyzwuv"  # for hints only


def _command_for(count: int) -> str:
    """The command word that matches a number of integrals (for hints)."""
    if count == 1:
        return "integrate"
    return f"{_ORDER_NAMES[count]} integrate" if count in _ORDER_NAMES else "multiple integrate"


def _variables_hint(count: int) -> str:
    """'... dx dy' or '... wrt x, y' with `count` example variables (2 to 6)."""
    names = _EXAMPLE_VARIABLES[:max(2, min(count, len(_EXAMPLE_VARIABLES)))]
    return "'... " + " ".join(f"d{n}" for n in names) + "' or '... wrt " + ", ".join(names) + "'"

# Leibniz notation: d/dx, d^2/dx^2, d2/dx2. Orders are at most 3 digits; a space or '(' must follow.
_ORDER = r"(?:[ \t]*\^[ \t]*([0-9]{1,3})|([0-9]{1,3}))?"
_LEIBNIZ_RE = re.compile(r"d" + _ORDER + r"[ \t]*/[ \t]*d[ \t]*([A-Za-z])" + _ORDER + r"(?=[ \t(])")
_LEIBNIZ_START_RE = re.compile(r"d[ \t]*(?:\^[ \t]*)?[0-9]*[ \t]*/[ \t]*d")
# Partial derivative notation: ∂/∂x, ∂^2/∂x^2.
_PARTIAL_RE = re.compile(r"∂" + _ORDER + r"[ \t]*/[ \t]*∂[ \t]*([A-Za-z])" + _ORDER + r"(?=[ \t(])")

# A keyword must stand alone: not glued to a preceding letter, digit, "_" or ".".
_WORD_RE = re.compile(r"(?<![A-Za-z0-9_.])[A-Za-z][A-Za-z0-9_]*")
_KEYWORDS = frozenset({"from", "to", "wrt", "with", "respect", "as", "at", "for"})
_DIFFERENTIAL_RE = re.compile(r"(?:^|(?<=[ \t)]))d([A-Za-z])[ \t]*$")
_ARROWS = ("->", "→")


@dataclass(frozen=True, slots=True)
class SafeCommand:
    """A parsed command. SymPy expressions are immutable; tuples keep the result immutable."""

    operation: str  # one of OPERATIONS
    expression: Expr | None = None  # integrand / function (None for solve)
    equations: tuple[tuple[Expr, Expr], ...] = ()  # solve only
    variables: tuple[Symbol, ...] = ()  # selected variable(s); one for integrate/diff/limit
    order: int = 1  # derivative order
    bounds: tuple[Expr, Expr] | None = None  # definite integral (lower, upper)
    point: Expr | None = None  # limit point
    direction: str | None = None  # limit direction: "+-", "+" or "-"
    ode: SafeODE | None = None  # ode only
    multi_bounds: tuple[tuple[Expr, Expr], ...] = ()  # definite multi_integrate only: (lower, upper) per variable
    # multi_integrate: `variables` in integration order, innermost integral first
    # ("double integrate f dx dy" -> (x, y): integrate over x, then over y).
    # multi_bounds[i] belongs to variables[i]; empty for an indefinite integral.
    # diff / partial: differentiate once per entry of `variables`, the whole sequence `order` times
    # (d^2/dx^2 f -> variables (x,), order 2; "partial f wrt x, y" -> variables (x, y), order 1).


# ---------------------------------------------------------------------------
# Splitting helpers (structure only; no maths is parsed here)
# ---------------------------------------------------------------------------

def _depths(text: str) -> list[int]:
    """Bracket depth before each character; rejects unbalanced parentheses."""
    depths, depth = [], 0
    for char in text:
        depths.append(depth)
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                raise MathSyntaxError("Unmatched ')'")
    if depth != 0:
        raise MathSyntaxError("Unclosed '('")
    return depths


def _markers(text: str) -> list[tuple[str, int, int]]:
    """Clause keywords at depth 0 as (keyword, start, end); 'with respect to' becomes 'wrt'."""
    depths = _depths(text)
    found = [
        (m.group(0).lower(), m.start(), m.end())
        for m in _WORD_RE.finditer(text)
        if depths[m.start()] == 0 and m.group(0).lower() in _KEYWORDS
    ]
    merged, index = [], 0
    while index < len(found):
        word, start, end = found[index]
        if word == "with":
            rest = found[index + 1:index + 3]
            if (
                [w for w, _, _ in rest] == ["respect", "to"]
                and not text[end:rest[0][1]].strip(" \t")
                and not text[rest[0][2]:rest[1][1]].strip(" \t")
            ):
                merged.append(("wrt", start, rest[1][2]))
                index += 3
                continue
            raise MathSyntaxError("Write 'with respect to x' or 'wrt x'")
        if word == "respect":
            raise MathSyntaxError("Write 'with respect to x' or 'wrt x'")
        merged.append((word, start, end))
        index += 1
    return merged


def _split_clauses(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Split text at its depth-0 keywords: head, [(keyword, clause text), ...]."""
    markers = _markers(text)
    if not markers:
        return text, []
    head = text[:markers[0][1]]
    clauses = []
    for position, (word, _, end) in enumerate(markers):
        stop = markers[position + 1][1] if position + 1 < len(markers) else len(text)
        clauses.append((word, text[end:stop]))
    return head, clauses


def _split_commas(text: str) -> list[str]:
    """Split at depth-0 commas (commas inside function calls are kept)."""
    depths = _depths(text)
    parts, start = [], 0
    for index, char in enumerate(text):
        if char == "," and depths[index] == 0:
            parts.append(text[start:index])
            start = index + 1
    parts.append(text[start:])
    return parts


def _split_differential(text: str) -> tuple[str, str | None]:
    """Remove a trailing differential such as 'dx' (after a space or ')')."""
    match = _DIFFERENTIAL_RE.search(text)
    if match is None:
        return text, None
    return text[:match.start()], match.group(1)


def _split_differentials(text: str) -> tuple[str, list[str]]:
    """Remove all trailing differentials ('... dx dy dz'); letters in written order.
    Each step removes at least two characters, so the loop is bounded by the input length."""
    letters: list[str] = []
    while True:
        text, letter = _split_differential(text)
        if letter is None:
            return text, letters[::-1]
        letters.append(letter)


def _require(text: str, what: str) -> str:
    stripped = text.strip(" \t")
    if not stripped:
        raise MathSyntaxError(f"The {what} is missing")
    return stripped


# ---------------------------------------------------------------------------
# Safe parsing of the parts
# ---------------------------------------------------------------------------

def _expression(text: str, what: str, limits: ParserLimits) -> Expr:
    return parse_safe_expression(_require(text, what), limits)


def _variable(text: str, limits: ParserLimits) -> Symbol:
    value = parse_safe_expression(_require(text, "variable"), limits)
    if not isinstance(value, Symbol):
        raise MathSyntaxError("A variable must be a single name such as x, t or theta")
    return value


class _TokenBudget:
    """Tokens of one command: all its parts share ParserLimits.max_tokens, so splitting an input
    into parts cannot exceed the limit of a single expression. One budget per command; never shared."""

    __slots__ = ("_limits", "_used", "undefined")

    def __init__(self, limits: ParserLimits) -> None:
        self._limits = limits
        self._used = 0
        self.undefined: UndefinedExpressionError | None = None

    def _tokens(self, text: str, what: str) -> tuple[Token, ...]:
        tokens = tokenize(_require(text, what), self._limits)
        self._used += len(tokens) - 1  # without the end token
        check_token_count(self._used, self._limits)  # before the part is parsed or built
        return tokens

    def expression(self, text: str, what: str) -> Expr:
        self._tokens(text, what)
        return parse_safe_expression(text.strip(" \t"), self._limits)

    def syntax(self, text: str, what: str) -> tuple[Token, ...]:
        """Check that `text` is one expression within all limits, without building or evaluating it.
        A statically undefined value (1/0) is still valid syntax: the first one is kept in `undefined`."""
        tokens = self._tokens(text, what)
        try:
            check_expression_statically(tokens, self._limits)
        except UndefinedExpressionError as exc:
            if self.undefined is None:
                self.undefined = exc
        return tokens

    def name(self, text: str) -> str:
        """A variable name by the tokenizer's rules: exactly one SYMBOL token (not a constant such
        as e, pi or I, not a function name, not a product such as xy)."""
        tokens = self._tokens(text, "variable")
        if len(tokens) != 2 or tokens[0].kind != SYMBOL:
            raise MathSyntaxError("A bound variable must be a single name such as x, t or theta")
        return tokens[0].text

    def variable(self, text: str) -> Symbol:
        value = self.expression(text, "variable")
        if not isinstance(value, Symbol):
            raise MathSyntaxError("A variable must be a single name such as x, t or theta")
        return value


def _names(symbols) -> str:
    names = [s.name for s in symbols]
    shown = ", ".join(names[:5])
    return shown + (", ..." if len(names) > 5 else "")


def _sorted_symbols(exprs) -> list[Symbol]:
    found = set()
    for expr in exprs:
        found |= expr.free_symbols
    return sorted(found, key=lambda s: s.name)


def _select_variable(expr: Expr, explicit: Symbol | None, hint: str) -> Symbol:
    """Use the explicit variable, or the only free symbol; otherwise ask instead of guessing."""
    if explicit is not None:
        return explicit
    symbols = _sorted_symbols([expr])
    if len(symbols) == 1:
        return symbols[0]
    if not symbols:
        raise AmbiguousNotationError(f"No variable found; say which one, e.g. {hint}")
    raise AmbiguousNotationError(f"Several variables ({_names(symbols)}); say which one, e.g. {hint}")


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def _solve(body: str, limits: ParserLimits) -> SafeCommand:
    if looks_like_ode(body):  # 'solve y' = y' is an ODE (as in the existing app)
        return _ode(body, limits)
    head, clauses = _split_clauses(body)
    keywords = tuple(word for word, _ in clauses)
    if keywords not in {(), ("for",)}:
        raise MathSyntaxError("Use 'solve <equation>[, <equation> ...] [for x[, y ...]]'")

    texts = _split_commas(head)
    if len(texts) > MAX_EQUATIONS:
        raise LimitExceededError("max_equations", f"At most {MAX_EQUATIONS} equations are allowed")
    equations = tuple(parse_safe_equation(_require(t, "equation"), limits) for t in texts)
    present = _sorted_symbols([side for pair in equations for side in pair])

    if clauses:
        names = _split_commas(clauses[0][1])
        if len(names) > MAX_VARIABLES:
            raise LimitExceededError("max_variables", f"At most {MAX_VARIABLES} variables are allowed")
        variables = tuple(_variable(n, limits) for n in names)
        if len(set(variables)) != len(variables):
            raise MathSyntaxError("A variable is listed twice after 'for'")
        missing = [v for v in variables if v not in present]
        if missing:
            raise MathSyntaxError(f"{_names(missing)} does not appear in the equations")
    elif len(equations) == 1:
        if len(present) != 1:
            raise AmbiguousNotationError(
                "No variable to solve for" if not present
                else f"Several variables ({_names(present)}); say which one, e.g. 'solve ... for x'"
            )
        variables = tuple(present)
    else:
        if not present or len(present) != len(equations):
            raise AmbiguousNotationError(
                f"{len(equations)} equations but {len(present)} variables; say which to solve for, e.g. 'for x, y'"
            )
        variables = tuple(present)
    return SafeCommand("solve", equations=equations, variables=variables)


_AND_RE = re.compile(r"(?<![A-Za-z0-9_.])and(?![A-Za-z0-9_])", re.IGNORECASE)


def _top_level(text: str, pattern: re.Pattern | str) -> list[tuple[int, int]]:
    """Spans of depth-0 matches of `pattern` (a regex or one character) in a balanced text."""
    depths = _depths(text)
    if isinstance(pattern, str):
        return [(i, i + 1) for i, char in enumerate(text) if char == pattern and depths[i] == 0]
    return [m.span() for m in pattern.finditer(text) if depths[m.start()] == 0]


def _split_separator(text: str) -> tuple[str, str] | None:
    """'1, y = 0' or '1 and y = 0' -> ('1', 'y = 0'): exactly one depth-0 ',' or 'and', not both."""
    separators = _top_level(text, ",") + _top_level(text, _AND_RE)
    if len(separators) != 1:
        return None
    start, end = separators[0]
    return text[:start], text[end:]


def _bound_pairs(
    clauses: list[tuple[str, str]], leading_wrt: bool = False
) -> tuple[list[tuple[str, str]], list[str], str | None] | None:
    """Structure only: 'from L1 to U1, L2 to U2 ... [dx dy | wrt ...]' -> ([(L1, U1), (L2, U2), ...],
    trailing differential letters, 'wrt' text or None), or None if the clauses do not have that shape
    (one 'from', then one or more 'to', each pair separated by exactly one depth-0 ',' or 'and';
    with `leading_wrt`, 'wrt ...' may also come first). The parts are not checked here."""
    words = [word for word, _ in clauses]
    wrt_text = None
    if leading_wrt and words and words[0] == "wrt":
        wrt_text, clauses, words = clauses[0][1], clauses[1:], words[1:]
    if words and words[-1] == "wrt":
        if wrt_text is not None:
            return None
        wrt_text, words = clauses[-1][1], words[:-1]
    if len(words) < 2 or words[0] != "from" or any(word != "to" for word in words[1:]):
        return None
    pairs, lower = [], clauses[0][1]
    to_texts = [text for _, text in clauses[1:len(words)]]
    for text in to_texts[:-1]:
        parts = _split_separator(text)
        if parts is None:
            return None
        pairs.append((lower, parts[0]))
        lower = parts[1]
    last, letters = (to_texts[-1], []) if wrt_text is not None else _split_differentials(to_texts[-1])
    pairs.append((lower, last))
    return pairs, letters, wrt_text


def _check_order(count: int, limits: ParserLimits) -> None:
    if count > limits.max_integral_order:
        raise LimitExceededError("max_integral_order", f"At most {limits.max_integral_order} integrals are allowed")


@dataclass(frozen=True, slots=True)
class _Bound:
    """One checked bound pair; nothing is built yet. `symbols` are the variable names written in the
    two bounds, read from the tokens: SymPy would drop y from 'y-y' or '0*y'."""

    name: str | None  # None for a plain pair '0 to 1'
    lower: str
    upper: str
    symbols: frozenset[str]
    glued: frozenset[str]  # see _glued_differentials


@dataclass(frozen=True, slots=True)
class _DefiniteParts:
    """The checked parts of a definite multiple integral. If `error` is set, a part is malformed and
    `bounds` / `explicit` are incomplete; `undefined` reports a statically undefined part (1/0)."""

    integrand: str
    glued: frozenset[str]  # in the integrand, see _glued_differentials
    bounds: tuple[_Bound, ...]
    explicit: tuple[str, ...]  # names from differentials and 'wrt', in written order
    sources: int  # how many places give explicit variables
    error: MathSyntaxError | None
    undefined: UndefinedExpressionError | None


def _symbol_names(tokens: tuple[Token, ...]) -> frozenset[str]:
    """Variable names only: functions (sin) and constants (e, pi, I) have their own token kinds."""
    return frozenset(token.text for token in tokens if token.kind == SYMBOL)


def _glued_differentials(tokens: tuple[Token, ...]) -> frozenset[str]:
    """Names written directly after a letter d: the tokenizer splits 'ydx' into y*d*x, so x is
    returned. 'd*x' and 'd x' are ordinary products."""
    return frozenset(
        after.text for before, after in zip(tokens, tokens[1:])
        if before.kind == after.kind == SYMBOL and before.text == "d" and after.position == before.position + 1
    )


def _check_bound(lower: str, upper: str, budget: _TokenBudget) -> _Bound:
    """Check a named pair ('x = 0' to '1') or a plain pair ('0' to '1'). Both sides are always checked,
    so a malformed lower bound does not hide the upper bound from the limits.
    Provisional: a plain bare variable ('y to 2') is ambiguous, as it reads like a named
    bound missing '= <lower>'; constants (pi, e) and other expressions are plain lower bounds."""
    name, value, lower_tokens, error = None, lower, (), None
    try:
        equals = _top_level(lower, "=")
        if len(equals) == 1:
            value = lower[equals[0][1]:]
            name = budget.name(lower[:equals[0][0]])
        lower_tokens = budget.syntax(value, "lower bound")  # any '=' left is rejected by the grammar
        if name is None and len(lower_tokens) == 2 and lower_tokens[0].kind == SYMBOL:
            shown = lower_tokens[0].text
            raise AmbiguousNotationError(
                f"A bare variable as a lower bound is ambiguous; write '{shown} = <lower> to <upper>' for a"
                f" bound of {shown}, or '({shown}) to <upper>'"
            )
    except MathSyntaxError as exc:
        error = exc
    upper_tokens = budget.syntax(upper, "upper bound")
    if error is not None:
        raise error
    return _Bound(
        name, value, upper,
        _symbol_names(lower_tokens) | _symbol_names(upper_tokens),
        _glued_differentials(lower_tokens) | _glued_differentials(upper_tokens),
    )


def _check_definite_multiple(
    head: str, clauses: list[tuple[str, str]], limits: ParserLimits, minimum_pairs: int, leading_wrt: bool = False
) -> _DefiniteParts | None:
    """Check the parts of a definite multiple integral without building or evaluating anything.

    None if the parts were not checked (no bound-pair structure, or fewer than `minimum_pairs` pairs).
    Otherwise the integrand, every name and bound, and every explicit variable (differentials, 'wrt')
    went through the safe tokenizer, grammar and static size guards; the first malformed part is
    returned as `error`. max_integral_order is checked against the bound pairs and the explicit
    variables before any part is parsed; all parts share one token budget; every part is checked even
    after a malformed one, so no part escapes the limits; resource-limit errors propagate."""
    shape = _bound_pairs(clauses, leading_wrt)
    if shape is None:
        return None
    pairs, tail_letters, wrt_text = shape
    integrand, head_letters = _split_differentials(head)
    letters = head_letters + tail_letters
    wrt_names = _split_commas(wrt_text) if wrt_text is not None else []
    _check_order(len(pairs), limits)  # before any part is parsed
    _check_order(max(len(letters), len(wrt_names)), limits)
    if len(pairs) < minimum_pairs:
        return None
    budget = _TokenBudget(limits)
    errors: list[MathSyntaxError] = []

    def attempt(check, *args):
        try:
            return check(*args)
        except MathSyntaxError as exc:
            errors.append(exc)
            return None

    integrand_tokens = attempt(budget.syntax, integrand, "integrand") or ()
    bounds = [attempt(_check_bound, lower, upper, budget) for lower, upper in pairs]
    explicit = [attempt(budget.name, name) for name in letters + wrt_names]
    return _DefiniteParts(
        integrand,
        _glued_differentials(integrand_tokens),
        tuple(bound for bound in bounds if bound is not None),
        tuple(name for name in explicit if name is not None),
        sum(1 for given in (head_letters, tail_letters, wrt_names) if given),
        errors[0] if errors else None,
        budget.undefined,
    )


def _integration_order(
    dependencies: tuple[tuple[str, frozenset[str]], ...], explicit: tuple[str, ...] | None = None
) -> tuple[str, ...]:
    """Order the integration variables, innermost first, so that no bound uses a variable that has
    already been integrated. `dependencies` holds (variable, names in its bounds) in written order;
    names that are not integration variables are free parameters and are ignored.

    Without `explicit`, the order is built from the outermost integral inwards: each step takes the
    last written variable whose bounds use none of the other remaining ones. Independent bounds
    therefore keep their written order, innermost first. An `explicit` order (the same variables) is
    returned as it is, or rejected if the bounds contradict it; it is never changed."""
    names = {name for name, _ in dependencies}
    for name, used in dependencies:
        if name in used:
            raise AmbiguousNotationError(f"The bounds of {name} must not contain {name}")
    remaining, outer_to_inner = list(dependencies), []
    while remaining:
        left = {name for name, _ in remaining}
        chosen = next((item for item in reversed(remaining) if not item[1] & left), None)
        if chosen is None:
            cycle = ", ".join(name for name, _ in remaining)
            raise MathSyntaxError(f"The bounds of {cycle} depend on each other in a circle")
        remaining.remove(chosen)
        outer_to_inner.append(chosen[0])
    order = tuple(reversed(outer_to_inner))
    if explicit is None:
        return order
    used_by = dict(dependencies)
    for index, name in enumerate(explicit):
        integrated = [inner for inner in explicit[:index] if inner in used_by[name] & names]
        if integrated:
            raise MathSyntaxError(
                f"The bounds of {name} use {integrated[0]}, which is integrated first in the given order"
                f" (innermost first); a possible order is {', '.join(order)}"
            )
    return explicit


def _is_multiple_integral(head: str, clauses: list[tuple[str, str]]) -> bool:
    """Two or more differentials (in the integrand or after 'to'), or 'wrt' with a list of variables."""
    parts = dict(clauses)
    if len(_split_differentials(head)[1]) > 1:
        return True
    if "to" in parts and len(_split_differentials(parts["to"])[1]) > 1:
        return True
    return "wrt" in parts and len(_split_commas(parts["wrt"])) > 1


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def _definite_multiple(parts: _DefiniteParts, limits: ParserLimits, required: int | None) -> SafeCommand:
    """Match the checked bounds to variables, order them, and only then build the expressions.
    `required` is the number of integrals named by the command word."""
    if parts.error is not None:
        raise parts.error
    bounds, explicit = parts.bounds, parts.explicit
    if parts.sources > 1:
        raise AmbiguousNotationError("Give the variables once: use either 'dx dy' or 'wrt x, y'")
    named = tuple(bound.name for bound in bounds if bound.name is not None)
    if named and len(named) != len(bounds):
        raise AmbiguousNotationError("Name every bound or none, e.g. 'from x = 0 to 1, y = 0 to 2'")
    if required is not None and len(bounds) != required:
        raise MathSyntaxError(
            f"A {_ORDER_NAMES[required]} integral needs exactly {required} bound pairs, got {len(bounds)}"
        )
    if explicit and len(explicit) != len(bounds):
        raise MathSyntaxError(
            f"{_count(len(bounds), 'bound pair')} but {_count(len(explicit), 'integration variable')};"
            " give one '<lower> to <upper>' pair per variable"
        )
    if len(bounds) < 2:
        raise MathSyntaxError("A multiple integral needs at least 2 bound pairs, e.g. 'from x = 0 to 1, y = 0 to 2'")
    if len(set(named)) != len(named) or len(set(explicit)) != len(explicit):
        raise MathSyntaxError("Each integration variable may appear only once")
    if not named and not explicit:
        raise AmbiguousNotationError(
            "Say which variable each bound belongs to, e.g. 'from x = 0 to 1, y = 0 to 2',"
            " or add the variables, e.g. 'dx dy'"
        )
    if named and explicit and set(named) != set(explicit):
        raise MathSyntaxError(
            f"The bounds are for {', '.join(named)} but the integration variables are {', '.join(explicit)}"
        )
    by_name = dict(zip(named or explicit, bounds))  # plain pairs: in the order of the variables
    glued = sorted(parts.glued.union(*(bound.glued for bound in bounds)) & by_name.keys())
    if glued:  # 'x*ydx': reading it as x*y*d*x would silently change the integrand
        raise AmbiguousNotationError(
            f"'d{glued[0]}' looks like a differential; put it at the end after a space, or write d*{glued[0]}"
        )
    order = _integration_order(
        tuple((name, bound.symbols) for name, bound in by_name.items()), explicit or None
    )
    if parts.undefined is not None:  # after the structure, before anything is built
        raise parts.undefined

    # Every part is within the limits and its tokens are already counted: build without the budget.
    expr = _expression(parts.integrand, "integrand", limits)
    built = tuple(
        (
            _expression(by_name[name].lower, "lower bound", limits),
            _expression(by_name[name].upper, "upper bound", limits),
        )
        for name in order
    )
    return SafeCommand(
        "multi_integrate", expression=expr, variables=tuple(Symbol(name) for name in order), multi_bounds=built
    )


def _multi_integrate(
    body: str, limits: ParserLimits, required: int | None, checked: _DefiniteParts | None = None
) -> SafeCommand:
    """Multiple integral; `required` is the number of integrals named by the command word.
    `checked` holds the parts of a definite one if the caller has already checked them."""
    if required is not None:
        _check_order(required, limits)
    head, clauses = _split_clauses(body)
    keywords = tuple(word for word, _ in clauses)
    if "from" in keywords or "to" in keywords:
        if checked is None:
            checked = _check_definite_multiple(head, clauses, limits, 1, leading_wrt=True)
        if checked is None:
            raise MathSyntaxError("Write the bounds as 'from x = 0 to 1, y = 0 to 2' after the integrand")
        return _definite_multiple(checked, limits, required)
    if keywords not in {(), ("wrt",)}:
        raise MathSyntaxError("Use 'double integrate <expr> dx dy' or 'double integrate <expr> wrt x, y'")

    head, letters = _split_differentials(head)
    if letters and clauses:
        raise AmbiguousNotationError("Give the variables once: use either 'dx dy' or 'wrt x, y'")
    names = letters or (_split_commas(clauses[0][1]) if clauses else [])
    if not names:
        raise AmbiguousNotationError(
            f"Say the integration variables in order, innermost first, e.g. {_variables_hint(required or 2)}"
        )
    _check_order(len(names), limits)  # before anything is parsed
    if required is None and len(names) < 2:
        raise MathSyntaxError("A multiple integral needs at least 2 variables, e.g. 'dx dy'")
    if required is not None and len(names) != required:
        raise MathSyntaxError(
            f"A {_ORDER_NAMES[required]} integral needs exactly {required} variables, got {len(names)};"
            f" for {len(names)} use '{_command_for(len(names))}'"
        )

    budget = _TokenBudget(limits)
    variables = tuple(budget.variable(name) for name in names)
    if len(set(variables)) != len(variables):
        raise MathSyntaxError("Each integration variable may appear only once")
    expr = budget.expression(head, "integrand")
    return SafeCommand("multi_integrate", expression=expr, variables=variables)


def _integrate(body: str, limits: ParserLimits) -> SafeCommand:
    head, clauses = _split_clauses(body)
    # Two or more complete bound pairs: a definite multiple integral. Checked once here;
    # a malformed list keeps the single-integral error unless differentials or 'wrt' make it multiple.
    checked = _check_definite_multiple(head, clauses, limits, 2)
    if checked is not None and checked.error is None:
        return _definite_multiple(checked, limits, None)
    if _is_multiple_integral(head, clauses):
        return _multi_integrate(body, limits, None, checked)
    keywords = tuple(word for word, _ in clauses)
    if keywords not in {(), ("wrt",), ("from", "to"), ("from", "to", "wrt")}:
        raise MathSyntaxError("Use 'integrate <expr> [dx] [from <lower> to <upper>]' or '... wrt x'")
    parts = dict(clauses)

    head, head_letter = _split_differential(head)
    upper_text = parts.get("to")
    tail_letter = None
    if upper_text is not None and "wrt" not in parts:
        upper_text, tail_letter = _split_differential(upper_text)
    given = [text for text in (head_letter, tail_letter, parts.get("wrt")) if text is not None]
    if len(given) > 1:
        raise AmbiguousNotationError("Give the variable once: use either 'dx' or 'wrt x'")
    explicit = _variable(given[0], limits) if given else None

    expr = _expression(head, "integrand", limits)
    bounds = None
    if "from" in parts:
        bounds = (_expression(parts["from"], "lower bound", limits), _expression(upper_text, "upper bound", limits))
    variable = _select_variable(expr, explicit, "'integrate x*y dx' or '... wrt x'")
    if bounds is not None and any(variable in b.free_symbols for b in bounds):
        raise AmbiguousNotationError(f"The bounds must not contain the integration variable {variable.name}")
    return SafeCommand("integrate", expression=expr, variables=(variable,), bounds=bounds)


def _differentiate(body: str, limits: ParserLimits) -> SafeCommand:
    leibniz = _LEIBNIZ_RE.match(body)
    if leibniz is not None:
        top_hat, top_plain, letter, bottom_hat, bottom_plain = leibniz.groups()
        top, bottom = top_hat or top_plain, bottom_hat or bottom_plain
        if top != bottom:
            raise MathSyntaxError("The derivative order must match, e.g. d^2/dx^2")
        order = int(top) if top is not None else 1
        rest = body[leibniz.end():]
        if _markers(rest):
            raise MathSyntaxError("Use either d/dx or 'wrt x', not both, and no other clause")
        explicit = _variable(letter, limits)
        expr = _expression(rest, "expression to differentiate", limits)
    elif _LEIBNIZ_START_RE.match(body):
        raise MathSyntaxError("Write the derivative as d/dx f, d^2/dx^2 f or d2/dx2 f")
    else:
        head, clauses = _split_clauses(body)
        if tuple(word for word, _ in clauses) not in {(), ("wrt",)}:
            raise MathSyntaxError("Use 'differentiate <expr> [wrt x]' or 'd/dx <expr>'")
        order = 1
        explicit = _variable(clauses[0][1], limits) if clauses else None
        expr = _expression(head, "expression to differentiate", limits)
    if order < 1:
        raise MathSyntaxError("The derivative order must be at least 1")
    if order > MAX_DERIVATIVE_ORDER:
        raise LimitExceededError("max_derivative_order", f"The derivative order must be 1 to {MAX_DERIVATIVE_ORDER}")
    variable = _select_variable(expr, explicit, "'differentiate x*y wrt x' or 'd/dx x*y'")
    return SafeCommand("diff", expression=expr, variables=(variable,), order=order)


def _check_derivative_count(count: int) -> None:
    if count < 1:
        raise MathSyntaxError("The derivative order must be at least 1")
    if count > MAX_DERIVATIVE_ORDER:
        raise LimitExceededError("max_derivative_order", f"At most {MAX_DERIVATIVE_ORDER} derivatives in total")


def _partial(body: str, limits: ParserLimits) -> SafeCommand:
    notation = _PARTIAL_RE.match(body)
    if notation is not None:
        top_hat, top_plain, letter, bottom_hat, bottom_plain = notation.groups()
        top, bottom = top_hat or top_plain, bottom_hat or bottom_plain
        if top != bottom:
            raise MathSyntaxError("The derivative order must match, e.g. ∂^2/∂x^2")
        order = int(top) if top is not None else 1
        _check_derivative_count(order)
        rest = body[notation.end():]
        if _markers(rest):
            raise MathSyntaxError("Use either ∂/∂x or 'wrt x', not both, and no other clause")
        variables = (_variable(letter, limits),)
        expr = _expression(rest, "expression to differentiate", limits)
        return SafeCommand("partial", expression=expr, variables=variables, order=order)
    if body.lstrip(" \t").startswith("∂"):
        raise MathSyntaxError("Write the partial derivative as ∂/∂x f or ∂^2/∂x^2 f")
    head, clauses = _split_clauses(body)
    if tuple(word for word, _ in clauses) not in {(), ("wrt",)}:
        raise MathSyntaxError("Use 'partial <expr> wrt x[, y ...]' or '∂/∂x <expr>'")
    expr = _expression(head, "expression to differentiate", limits)
    if clauses:
        names = _split_commas(clauses[0][1])
        _check_derivative_count(len(names))
        variables = tuple(_variable(n, limits) for n in names)
    else:
        variables = (_select_variable(expr, None, "'partial x*y wrt x'"),)
    return SafeCommand("partial", expression=expr, variables=variables)


def _ode(body: str, limits: ParserLimits) -> SafeCommand:
    result = parse_safe_ode(body, limits)
    return SafeCommand("ode", variables=(result.variable,), order=result.order, ode=result)


def _limit(body: str, limits: ParserLimits) -> SafeCommand:
    depths = _depths(body)
    separators = [(start, end) for word, start, end in _markers(body) if word in {"as", "at"}]
    separators += [(i, i + 1) for i, char in enumerate(body) if char == "," and depths[i] == 0]
    if len(separators) != 1:
        raise MathSyntaxError("Use 'limit <expr> as x -> <point>' (one 'as' or one comma)")
    start, end = separators[0]
    expr_text, target = body[:start], body[end:]
    if _markers(expr_text):
        raise MathSyntaxError("Use 'limit <expr> as x -> <point>'")

    target_depths = _depths(target)
    arrows = [
        (i, i + len(arrow)) for arrow in _ARROWS for i in range(len(target))
        if target.startswith(arrow, i) and target_depths[i] == 0
    ]
    arrows += [(s, e) for word, s, e in _markers(target) if word == "to"]
    arrows += [(i, i + 1) for i, char in enumerate(target) if char == "=" and target_depths[i] == 0]
    if len(arrows) != 1 or len(_markers(target)) != sum(1 for w, _, _ in _markers(target) if w == "to"):
        raise MathSyntaxError("Write the target as 'x -> 0', 'x to 0' or 'x = 0'")
    split_start, split_end = arrows[0]
    variable = _variable(target[:split_start], limits)

    point_text = _require(target[split_end:], "limit point")
    direction = "+-"
    if len(point_text) > 1 and point_text[-1] in "+-":
        direction, point_text = point_text[-1], point_text[:-1]
    point = _expression(point_text, "limit point", limits)
    if direction != "+-" and point in (oo, -oo):
        raise MathSyntaxError("A one-sided limit needs a finite point")
    if variable in point.free_symbols:
        raise AmbiguousNotationError("The limit point must not contain the limit variable")
    expr = _expression(expr_text, "expression", limits)
    return SafeCommand("limit", expression=expr, variables=(variable,), point=point, direction=direction)


_HANDLERS = MappingProxyType({
    "solve": _solve, "integrate": _integrate, "diff": _differentiate, "partial": _partial,
    "limit": _limit, "ode": _ode,
})


def parse_safe_command(text: str, limits: ParserLimits = DEFAULT_LIMITS) -> SafeCommand:
    """Safely parse an untrusted solve / integrate / differentiate / partial / limit / ode command."""
    check_limits_object(limits)
    if not isinstance(text, str):
        raise MathSyntaxError("Input must be text.")
    text = str.__str__(text)  # plain str copy
    check_input_length(text, limits)
    stripped = text.strip(" \t")
    if not stripped:
        raise MathSyntaxError("Please enter a command.")

    match = _COMMAND_RE.match(stripped)
    if match is not None:
        words = match.group(1).lower().split()
        body = stripped[match.end():]
        _require(body, "expression after the command word")
        if words[0] in _MULTI_INTEGRAL_ORDER:
            return _multi_integrate(body, limits, _MULTI_INTEGRAL_ORDER[words[0]])
        return _HANDLERS[_COMMAND_OPERATION[" ".join(words)]](body, limits)
    if _LEIBNIZ_START_RE.match(stripped):
        return _differentiate(stripped, limits)
    if stripped.startswith("∂"):
        return _partial(stripped, limits)
    if looks_like_ode(stripped):  # a bare "y'' + y = 0" is an ODE (as in the existing app)
        return _ode(stripped, limits)
    raise MathSyntaxError("Unknown command. Start with solve, integrate, differentiate, d/dx, partial, limit or ode.")
