"""Task 02B-2 step 4B-2: safe definite multiple integrals in mathbridge/parser/commands.py.

Expected structures and values are derived by hand (geometry, antiderivatives on paper) or from an
independent brute-force specification of the ordering rule, never from the code under test. The old
parser/solver is only a secondary comparison. Fuzzing runs in an isolated subprocess with a timeout.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from itertools import permutations
from pathlib import Path

import pytest
from sympy import E, Integer, Rational, Symbol, cos, exp, integrate, oo, pi, simplify, sin, sqrt

from mathbridge.parser import builder, commands
from mathbridge.parser.commands import SafeCommand, _integration_order, parse_safe_command
from mathbridge.parser.latex import parse_safe_latex
from mathbridge.parser.limits import LimitExceededError, ParserLimits, UndefinedExpressionError
from mathbridge.parser.tokenizer import AmbiguousNotationError, MathSyntaxError

REPO_ROOT = Path(__file__).resolve().parents[1]
x, y, z, a, b, c, d, r, t, theta = (Symbol(n) for n in ("x", "y", "z", "a", "b", "c", "d", "r", "t", "theta"))


def _definite(expr, *bounds) -> SafeCommand:
    """Bounds as (variable, lower, upper), innermost first."""
    return SafeCommand(
        "multi_integrate", expression=Integer(expr) if isinstance(expr, int) else expr,
        variables=tuple(entry[0] for entry in bounds),
        multi_bounds=tuple(
            tuple(Integer(side) if isinstance(side, int) else side for side in entry[1:]) for entry in bounds
        ),
    )


# ---------------------------------------------------------------------------
# Exact structure: expression, variables, order and bounds
# ---------------------------------------------------------------------------

EXACT = {
    # named, independent: written order is kept, innermost first
    "double integrate x*y from x = 0 to 1, y = 0 to 2": _definite(x * y, (x, 0, 1), (y, 0, 2)),
    "double integrate x*y from y = 0 to 2, x = 0 to 1": _definite(x * y, (y, 0, 2), (x, 0, 1)),
    "iint x*y from x = 0 to 1 and y = 0 to 2": _definite(x * y, (x, 0, 1), (y, 0, 2)),
    "triple integral of 1 from z = 0 to 1, x = 0 to 2, y = 0 to 3": _definite(1, (z, 0, 1), (x, 0, 2), (y, 0, 3)),
    "quadruple integrate 1 from a = 0 to 1, b = 0 to 2, x = 0 to 3, y = 0 to 4":
        _definite(1, (a, 0, 1), (b, 0, 2), (x, 0, 3), (y, 0, 4)),
    "multiple integrate x from x = 0 to 1, y = 0 to 2": _definite(x, (x, 0, 1), (y, 0, 2)),
    # named, dependent: a variable used by another bound is integrated later
    "double integrate x*y from x = 0 to 1, y = 0 to x": _definite(x * y, (y, 0, x), (x, 0, 1)),
    "double integrate x*y from y = 0 to x, x = 0 to 1": _definite(x * y, (y, 0, x), (x, 0, 1)),
    "integrate 1 from x = 0 to 1, y = 0 to 1 - x, z = 0 to 1 - x - y":
        _definite(1, (z, 0, 1 - x - y), (y, 0, 1 - x), (x, 0, 1)),
    "integrate 1 from y = 0 to 1 - x, z = 0 to 1 - x - y, x = 0 to 1":
        _definite(1, (z, 0, 1 - x - y), (y, 0, 1 - x), (x, 0, 1)),
    # partly dependent, ties by written order (outermost first: the last independent one)
    "integrate 1 from x = 0 to 1, y = 0 to x, z = 0 to 2": _definite(1, (y, 0, x), (x, 0, 1), (z, 0, 2)),
    "integrate 1 from x = 0 to 1, y = 0 to 2, z = 0 to x": _definite(1, (z, 0, x), (x, 0, 1), (y, 0, 2)),
    # explicit order, named bounds matched by name
    "double integrate x*y from x = 0 to 1, y = 0 to 2 dy dx": _definite(x * y, (y, 0, 2), (x, 0, 1)),
    "integrate x*y dy dx from x = 0 to 1, y = 0 to 2": _definite(x * y, (y, 0, 2), (x, 0, 1)),
    "integrate x*y from x = 0 to 1, y = 0 to x wrt y, x": _definite(x * y, (y, 0, x), (x, 0, 1)),
    "integrate x*y wrt y, x from x = 0 to 1, y = 0 to x": _definite(x * y, (y, 0, x), (x, 0, 1)),
    "integrate x*y with respect to y, x from x = 0 to 1, y = 0 to x": _definite(x * y, (y, 0, x), (x, 0, 1)),
    # an explicit valid order differs from the automatic one (z, x, y) and is kept
    "integrate 1 from x = 0 to 1, y = 0 to 2, z = 0 to x dy dz dx": _definite(1, (y, 0, 2), (z, 0, x), (x, 0, 1)),
    # plain bounds: position i belongs to variable i
    "double integrate x*y dx dy from 0 to 1, 0 to 2": _definite(x * y, (x, 0, 1), (y, 0, 2)),
    "double integrate x*y dy dx from 0 to 1, 0 to 2": _definite(x * y, (y, 0, 1), (x, 0, 2)),
    "double integrate x*y from 0 to 1, 0 to 2 dx dy": _definite(x * y, (x, 0, 1), (y, 0, 2)),
    "integrate x*y from 0 to y, 0 to 1 wrt x, y": _definite(x * y, (x, 0, y), (y, 0, 1)),
    "integrate x*y dx dy from (y) to 1, 0 to 1": _definite(x * y, (x, y, 1), (y, 0, 1)),
    "iiint 1 dz dy dx from 0 to x + y, 0 to x, 0 to 1": _definite(1, (z, 0, x + y), (y, 0, x), (x, 0, 1)),
    # free parameters stay symbolic, also the name of a variable that is only in the integrand
    "integrate x*y from x = a to b, y = c to d": _definite(x * y, (x, a, b), (y, c, d)),
    "integrate x*y*z from x = 0 to z, y = 0 to a*x": _definite(x * y * z, (y, 0, a * x), (x, 0, z)),
    # reversed, equal, negative, infinite and symbolic constant bounds are kept as written
    "integrate x*y from x = 1 to 0, y = 2 to -3": _definite(x * y, (x, 1, 0), (y, 2, -3)),
    "integrate x*y from x = 1 to 1, y = a to a": _definite(x * y, (x, 1, 1), (y, a, a)),
    "integrate x*y from x = -2 to -1, y = -1/2 to 1/2":
        _definite(x * y, (x, -2, -1), (y, Rational(-1, 2), Rational(1, 2))),
    "integrate exp(-x^2-y^2) from x = -oo to oo, y = -oo to oo":
        _definite(exp(-x**2 - y**2), (x, -oo, oo), (y, -oo, oo)),
    "integrate r from r = 0 to cos(theta), theta = -pi/2 to pi/2":
        _definite(r, (r, 0, cos(theta)), (theta, -pi / 2, pi / 2)),
    # functions and constants are not dependencies: e is E, sin is a function
    "integrate x*y from x = sin(1) to e, y = 0 to sqrt(2)": _definite(x * y, (x, sin(1), E), (y, 0, sqrt(2))),
    "integrate x*y from y = 0 to 1, x = 0 to max(y, 2*y, 1)":
        _definite(x * y, (x, 0, builder.FUNCTIONS["max"](y, 2 * y, 1)), (y, 0, 1)),
    # indexed and Greek names; the Unicode spelling is the same variable
    "integrate 1 from θ = 0 to 1, r = 0 to theta": _definite(1, (r, 0, theta), (theta, 0, 1)),
    "integrate 1 from x1 = 0 to 1, x2 = 0 to x1": _definite(1, (Symbol("x2"), 0, Symbol("x1")), (Symbol("x1"), 0, 1)),
    # separated products with d stay products
    "integrate x*d*y from x = 0 to 1, y = 0 to 2": _definite(x * d * y, (x, 0, 1), (y, 0, 2)),
}


@pytest.mark.parametrize("text", list(EXACT))
def test_exact_structure(text: str) -> None:
    command = parse_safe_command(text)
    assert command == EXACT[text]
    assert command.bounds is None  # the single-integral field keeps its meaning
    assert len(command.multi_bounds) == len(command.variables)


def test_single_and_indefinite_results_have_no_multi_bounds() -> None:
    assert parse_safe_command("integrate x from 0 to 1") == SafeCommand(
        "integrate", expression=x, variables=(x,), bounds=(Integer(0), Integer(1))
    )
    assert parse_safe_command("integrate x*y dx dy").multi_bounds == ()


def test_result_is_immutable() -> None:
    command = parse_safe_command("integrate x*y from x = 0 to 1, y = 0 to x")
    assert type(command.multi_bounds) is tuple and all(type(pair) is tuple for pair in command.multi_bounds)
    with pytest.raises(FrozenInstanceError):
        command.multi_bounds = ()
    hash(command)


# ---------------------------------------------------------------------------
# Values: the iterated integral of the parsed structure equals a value derived by hand
# ---------------------------------------------------------------------------

VALUES = {
    # box: (1/2)(2) = 1
    "integrate x*y from x = 0 to 1, y = 0 to 2": Integer(1),
    # triangle 0 <= y <= x <= 1: int x * x^2/2 dx = 1/8; in the wrong roles (0 <= x <= 1, y free) it differs
    "integrate x*y from x = 0 to 1, y = 0 to x": Rational(1, 8),
    # asymmetric integrand on the same triangle: int x * x dx = 1/3
    "integrate x from x = 0 to 1, y = 0 to x": Rational(1, 3),
    # triangle 0 <= x <= y <= 1 (plain pairs): int y^2/2 dy = 1/6
    "integrate x dx dy from 0 to y, 0 to 1": Rational(1, 6),
    # region between y = x^2 and y = x: 1/2 - 1/3
    "integrate 1 from x = 0 to 1, y = x^2 to x": Rational(1, 6),
    # volume of the unit simplex: 1/3!
    "integrate 1 from x = 0 to 1, y = 0 to 1 - x, z = 0 to 1 - x - y": Rational(1, 6),
    # disc of radius a in polar coordinates: pi a^2
    "integrate r from r = 0 to a, theta = 0 to 2*pi": pi * a**2,
    # circle r = cos(theta) has diameter 1: area pi/4
    "integrate r from r = 0 to cos(theta), theta = -pi/2 to pi/2": pi / 4,
    # half disc of radius 1: area pi/2
    "integrate 1 from x = -1 to 1, y = 0 to sqrt(1 - x^2)": pi / 2,
    # sphere of radius 1: 4 pi / 3
    "iiint r^2*sin(t) from r = 0 to 1, t = 0 to pi, theta = 0 to 2*pi": 4 * pi / 3,
    # one reversed bound changes the sign, two keep it, equal bounds give 0
    "integrate x*y from x = 1 to 0, y = 0 to 2": Integer(-1),
    "integrate x*y from x = 1 to 0, y = 2 to 0": Integer(1),
    "integrate x*y from x = 1 to 1, y = 0 to 2": Integer(0),
    # free parameters: (b^2 - a^2)/2 * c
    "integrate x from x = a to b, y = 0 to c": (b**2 - a**2) * c / 2,
}


@pytest.mark.parametrize("text", list(VALUES))
def test_iterated_value(text: str) -> None:
    command = parse_safe_command(text)
    value = command.expression
    for variable, (lower, upper) in zip(command.variables, command.multi_bounds):  # innermost first
        value = integrate(value, (variable, lower, upper))
    assert simplify(value - VALUES[text]) == 0


# ---------------------------------------------------------------------------
# Rejected structures
# ---------------------------------------------------------------------------

_AMBIGUOUS, _SYNTAX = AmbiguousNotationError, MathSyntaxError
REJECTED = {
    # self-dependency
    "integrate x*y from x = 0 to x, y = 0 to 1": (_AMBIGUOUS, "The bounds of x must not contain x"),
    "integrate x*y from x = 0 to 1, y = y^2 to 1": (_AMBIGUOUS, "The bounds of y must not contain y"),
    "integrate x*y dx dy from 0 to x, 0 to 1": (_AMBIGUOUS, "The bounds of x must not contain x"),
    # cycles
    "integrate x*y from x = 0 to y, y = 0 to x": (_SYNTAX, "The bounds of x, y depend on each other in a circle"),
    "integrate 1 from x = 0 to y, y = 0 to z, z = 0 to x": (_SYNTAX, "in a circle"),
    "integrate 1 from x = 0 to y, y = 0 to x, z = 0 to 1": (_SYNTAX, "The bounds of x, y depend"),
    "integrate x*y dx dy from 0 to y, 0 to x": (_SYNTAX, "in a circle"),
    "integrate x*y from x = 0 to y, y = 0 to x dx dy": (_SYNTAX, "in a circle"),
    # an explicit order that contradicts the bounds is not repaired
    "integrate x*y from x = 0 to 1, y = 0 to x dx dy": (_SYNTAX, "a possible order is y, x"),
    "integrate x*y wrt x, y from x = 0 to 1, y = 0 to x": (_SYNTAX, "The bounds of y use x"),
    "integrate x*y dx dy from 0 to 1, 0 to x": (_SYNTAX, "The bounds of y use x"),
    # dependencies that SymPy would simplify away still count
    "integrate x*y from x = 0 to y - y, y = 0 to x - x": (_SYNTAX, "in a circle"),
    "integrate x*y from x = 0 to 0*y, y = 0 to 0*x": (_SYNTAX, "in a circle"),
    "integrate x*y from x = 0 to x - x, y = 0 to 1": (_AMBIGUOUS, "The bounds of x must not contain x"),
    "integrate x*y from x = 0 to y^0, y = 0 to 1 dy dx": (_SYNTAX, "The bounds of x use y"),
    "integrate x*y from x = 0 to y/y, y = 0 to 1 dy dx": (_SYNTAX, "The bounds of x use y"),
    # inside functions and glued products
    "integrate x*y from x = 0 to sin(cos(y)), y = 0 to sqrt(x)": (_SYNTAX, "in a circle"),
    "integrate x*y from x = 0 to ay, y = 0 to 2x": (_SYNTAX, "in a circle"),
    # duplicates
    "integrate x*y from x = 0 to 1, x = 0 to 2": (_SYNTAX, "only once"),
    "integrate 1 from θ = 0 to 1, theta = 0 to 2": (_SYNTAX, "only once"),
    "integrate x*y dx dx from 0 to 1, 0 to 2": (_SYNTAX, "only once"),
    "integrate x*y from x = 0 to 1, y = 0 to 2 wrt x, x": (_SYNTAX, "only once"),
    # mixed named and plain
    "integrate x*y from x = 0 to 1, 0 to 2": (_AMBIGUOUS, "Name every bound or none"),
    "integrate x*y dx dy from 0 to 1, y = 0 to 2": (_AMBIGUOUS, "Name every bound or none"),
    # no variables
    "double integrate x*y from 0 to 1, 0 to 2": (_AMBIGUOUS, "Say which variable"),
    # counts
    "double integrate x*y from x = 0 to 1": (_SYNTAX, "exactly 2 bound pairs, got 1"),
    "double integrate 1 from x = 0 to 1, y = 0 to 1, z = 0 to 1": (_SYNTAX, "exactly 2 bound pairs, got 3"),
    "triple integrate 1 from x = 0 to 1, y = 0 to 1": (_SYNTAX, "exactly 3 bound pairs, got 2"),
    "multiple integrate x from x = 0 to 1": (_SYNTAX, "at least 2 bound pairs"),
    "multiple integrate x dx from 0 to 1": (_SYNTAX, "at least 2 bound pairs"),
    "integrate x*y dx dy dz from 0 to 1, 0 to 2": (_SYNTAX, "2 bound pairs but 3 integration variables"),
    "integrate x*y dx from x = 0 to 1, y = 0 to 2": (_SYNTAX, "2 bound pairs but 1 integration variable;"),
    # names that do not match
    "integrate x*y from x = 0 to 1, y = 0 to 2 dx dz": (_SYNTAX, "The bounds are for x, y but"),
    # variables given in two places
    "integrate x*y dx dy from 0 to 1, 0 to 2 wrt x, y": (_AMBIGUOUS, "Give the variables once"),
    "integrate x*y dx from x = 0 to 1, y = 0 to 2 dy": (_AMBIGUOUS, "Give the variables once"),
    # glued differentials would become products
    "integrate x*ydx from x = 0 to 1, y = 0 to 2": (_AMBIGUOUS, "'dx' looks like a differential"),
    "double integrate xdy from x = 0 to 1, y = 0 to 2": (_AMBIGUOUS, "'dy' looks like a differential"),
    "integrate x*y from x = 0 to 1, y = 0 to adx": (_AMBIGUOUS, "'dx' looks like a differential"),
    # ambiguous or malformed bounds
    "integrate x*y dx dy from y to 1, 0 to 1": (_AMBIGUOUS, r"'\(y\) to <upper>'"),
    "double integrate x*y from x = 0 to 1, e = 0 to 2": (_SYNTAX, "single name"),
    "double integrate x*y from x = 0 to 1, sin = 0 to 2": (_SYNTAX, "single name"),
    "double integrate x*y from x = 0 to , y = 0 to 2": (_SYNTAX, "upper bound is missing"),
    "double integrate x*y from x = to 1, y = 0 to 2": (_SYNTAX, "lower bound is missing"),
    "double integrate from x = 0 to 1, y = 0 to 2": (_SYNTAX, "integrand is missing"),
    "double integrate x*y from x = 0 to 1; y = 0 to 2": (_SYNTAX, "Write the bounds as"),
    "double integrate x*y from x = 0 to 1, y = 0 to 2, ": (_SYNTAX, "Commas are only allowed"),
    "double integrate x*y from x = 0 to y = 1, y = 0 to 2": (_SYNTAX, "="),
    # single named bounds are a separate, later task
    "integrate x from x = 0 to 1": (_SYNTAX, "'=' is not allowed"),
}


@pytest.mark.parametrize("text", list(REJECTED))
def test_rejected(text: str) -> None:
    error, message = REJECTED[text]
    with pytest.raises(error, match=message) as info:
        parse_safe_command(text)
    assert type(info.value) is error


@pytest.mark.parametrize("text", [
    "double integrate x*y from x = 0 to 1/0, y = 0 to 2",
    "integrate 1/0 from x = 0 to 1, y = 0 to 2",
    "integrate x*y dx dy from 0 to 1, 0^-1 to 2",
])
def test_undefined_parts_are_reported_before_building(text: str, monkeypatch) -> None:
    _forbid_building(monkeypatch)
    with pytest.raises(UndefinedExpressionError):
        parse_safe_command(text)


# ---------------------------------------------------------------------------
# Ordering rule against an independent brute-force specification
# ---------------------------------------------------------------------------

def _is_valid(order: tuple[str, ...], used: dict[str, set[str]]) -> bool:
    """No bound uses its own variable or one that is integrated further inside."""
    return all(not (used[name] & set(order[: index + 1])) for index, name in enumerate(order))


def _specified_order(names: list[str], used: dict[str, set[str]]) -> tuple[str, ...] | None:
    """Of all valid orders: outermost variable written as late as possible, then the next one, ..."""
    valid = [order for order in permutations(names) if _is_valid(order, used)]
    return max(valid, key=lambda order: [names.index(name) for name in reversed(order)]) if valid else None


def _random_dependencies(rng: random.Random) -> tuple[list[str], dict[str, set[str]]]:
    names = rng.sample("xyzuv", rng.randint(2, 5))
    density = rng.choice([0.0, 0.1, 0.25, 0.5])
    used = {n: {m for m in names if (m != n or rng.random() < 0.1) and rng.random() < density} for n in names}
    for name in names:
        used[name] |= {p for p in "ab" if rng.random() < 0.2}  # free parameters
    return names, used


def test_ordering_matches_brute_force() -> None:
    rng = random.Random(4022)
    accepted = rejected = 0
    for _ in range(1500):
        names, used = _random_dependencies(rng)
        dependencies = tuple((name, frozenset(used[name])) for name in names)
        expected = _specified_order(names, used)
        if expected is None:
            rejected += 1
            with pytest.raises(MathSyntaxError):
                _integration_order(dependencies)
        else:
            accepted += 1
            assert _integration_order(dependencies) == expected
        explicit = tuple(rng.sample(names, len(names)))
        if _is_valid(explicit, used):
            assert _integration_order(dependencies, explicit) == explicit
        else:
            with pytest.raises(MathSyntaxError):
                _integration_order(dependencies, explicit)
    assert accepted > 300 and rejected > 300


def test_parsed_order_matches_brute_force() -> None:
    """The same specification through the public entry point, with dependencies SymPy would cancel."""
    rng = random.Random(4023)
    accepted = 0
    for _ in range(400):
        names, used = _random_dependencies(rng)
        uppers = {
            n: "1" + "".join(rng.choice([" + {0}", " + 0*{0}", " + {0} - {0}"]).format(m) for m in sorted(used[n]))
            for n in names
        }
        text = "integrate 1 from " + ", ".join(f"{n} = 0 to {uppers[n]}" for n in names)
        expected = _specified_order(names, used)
        if expected is None:
            with pytest.raises(MathSyntaxError):
                parse_safe_command(text)
            continue
        accepted += 1
        command = parse_safe_command(text)
        assert tuple(v.name for v in command.variables) == expected, text
        for variable, (lower, upper) in zip(command.variables, command.multi_bounds):
            assert lower == 0
            assert upper == builder.parse_safe_expression(uppers[variable.name]), text
    assert accepted > 100


# ---------------------------------------------------------------------------
# Resource limits: exact boundaries on every route
# ---------------------------------------------------------------------------

def _sum_of_a(token_count: int) -> str:
    """'a+a+...+a' with exactly token_count tokens (odd)."""
    assert token_count % 2 == 1
    return "+".join(["a"] * ((token_count + 1) // 2))


# {S} is '-1' (2 tokens) for exactly 300 tokens in total and '--1' (3 tokens) for 301
ROUTES_300 = {
    # z 1 + x 1 + L 149 + S 2 + y 1 + 0 1 + U 145 = 300
    "plain command, named": "integrate z from x = {L149} to {S}, y = 0 to {U145}",
    "command word, named": "double integrate z from x = {L149} to {S}, y = 0 to {U145}",
    # ... with two explicit variables: L 147
    "named, trailing dx dy": "integrate z from x = {L147} to {S}, y = 0 to {U145} dx dy",
    "named, trailing wrt": "integrate z from x = {L147} to {S}, y = 0 to {U145} wrt x, y",
    "named, leading dx dy": "double integrate z dx dy from x = {L147} to {S}, y = 0 to {U145}",
    "named, leading wrt": "integrate z wrt x, y from x = {L147} to {S}, y = 0 to {U145}",
    # z 1 + L 149 + S 2 + 0 1 + U 145 + variables 2 = 300
    "plain pairs, leading dx dy": "integrate z dx dy from {L149} to {S}, 0 to {U145}",
    "plain pairs, trailing dx dy": "iint z from {L149} to {S}, 0 to {U145} dx dy",
    "plain pairs, leading wrt": "multiple integrate z wrt x, y from {L149} to {S}, 0 to {U145}",
}


@pytest.mark.parametrize("route", list(ROUTES_300))
def test_exact_token_boundary(route: str) -> None:
    template = ROUTES_300[route]
    parts = {"L149": _sum_of_a(149), "L147": _sum_of_a(147), "U145": _sum_of_a(145)}
    command = parse_safe_command(template.format(S="-1", **parts))  # 300: each token is counted once
    lower_a = 75 if "L149" in template else 74
    assert command == _definite(z, (x, lower_a * a, -1), (y, 0, 73 * a))
    with pytest.raises(LimitExceededError) as info:
        parse_safe_command(template.format(S="--1", **parts))
    assert info.value.limit_name == "max_tokens"


_SEVEN = "abcxyzt"
ORDER_ROUTES = {
    "plain command": lambda names: "integrate 1 from " + ", ".join(f"{n} = 0 to 1" for n in names),
    "command word": lambda names: "multiple integrate 1 from " + ", ".join(f"{n} = 0 to 1" for n in names),
    "differentials": lambda names: (
        "integrate 1 " + " ".join(f"d{n}" for n in names) + " from " + ", ".join(["0 to 1"] * len(names))
    ),
    "wrt": lambda names: "integrate 1 from " + ", ".join(["0 to 1"] * len(names)) + " wrt " + ", ".join(names),
}


@pytest.mark.parametrize("route", list(ORDER_ROUTES))
def test_exact_order_boundary(route: str) -> None:
    make = ORDER_ROUTES[route]
    command = parse_safe_command(make(_SEVEN[:6]))
    assert command == _definite(1, *((Symbol(n), 0, 1) for n in _SEVEN[:6]))
    with pytest.raises(LimitExceededError) as info:
        parse_safe_command(make(_SEVEN))
    assert info.value.limit_name == "max_integral_order"
    with pytest.raises(LimitExceededError):
        parse_safe_command(make("xyz"), ParserLimits(max_integral_order=2))


_LIMIT_ROUTES = [
    "integrate {} from x = 0 to 1, y = 0 to 2",
    "integrate z from x = {} to 1, y = 0 to 2",
    "double integrate z from x = 0 to 1, y = 0 to {}",
    "integrate z dx dy from 0 to {}, 0 to 2",
    "integrate z wrt x, y from 0 to 1, {} to 2",
    "iint z from 0 to 1, 0 to {} dx dy",
]
_LIMIT_PARTS = {
    "2^101": "max_exponent",
    "a^101": "max_exponent",
    "9^9^9": "max_exponent",
    "(2^100)^100": "max_result_digits",
    "exp(exp(100.0))": "max_result_digits",
    "(10^6)!": "max_result_digits",
    "1e999999999": "max_result_digits",
    "1" * 51: "max_number_digits",
    "(" * 31 + "1" + ")" * 31: "max_depth",
}


@pytest.mark.parametrize("template", _LIMIT_ROUTES)
@pytest.mark.parametrize("part", list(_LIMIT_PARTS), ids=lambda part: part[:16])
def test_static_limits_on_every_route(template: str, part: str, monkeypatch) -> None:
    _forbid_building(monkeypatch)
    with pytest.raises(LimitExceededError) as info:
        parse_safe_command(template.format(part))
    assert info.value.limit_name == _LIMIT_PARTS[part]


def test_limits_hidden_from_the_static_walk_are_caught_by_the_builder() -> None:
    # (a^100)^100 is symbolic for the static estimate; the builder's own guard rejects it
    with pytest.raises(LimitExceededError) as info:
        parse_safe_command("integrate z from x = 0 to (a^100)^100, y = 0 to 2")
    assert info.value.limit_name == "max_exponent"


# ---------------------------------------------------------------------------
# Nothing is built before all checks have passed; nothing is integrated
# ---------------------------------------------------------------------------

def _forbid_building(monkeypatch) -> None:
    def forbidden(*_args, **_kwargs):
        raise AssertionError("built before all checks passed")

    monkeypatch.setattr(commands, "parse_safe_expression", forbidden)
    monkeypatch.setattr(commands, "Symbol", forbidden)
    monkeypatch.setattr(builder, "build", forbidden)


@pytest.mark.parametrize("text", [t for t in REJECTED if t != "integrate x from x = 0 to 1"])
def test_rejected_structures_are_never_built(text: str, monkeypatch) -> None:
    _forbid_building(monkeypatch)
    with pytest.raises(MathSyntaxError):
        parse_safe_command(text)


def test_parsing_does_not_integrate(monkeypatch) -> None:
    from sympy import Integral

    def forbidden(*_args, **_kwargs):
        raise AssertionError("integration during parsing")

    monkeypatch.setattr(Integral, "__new__", forbidden)
    monkeypatch.setattr(Integral, "doit", forbidden)
    for text, expected in EXACT.items():
        assert parse_safe_command(text) == expected


PAYLOADS = [
    "double integrate x*y from x = 0 to __import__('os'), y = 0 to 1",
    "double integrate x*y from x = 0 to y.real, y = 0 to 1",
    "double integrate x*y from x.real = 0 to 1, y = 0 to 1",
    "double integrate x*y from __class__ = 0 to 1, y = 0 to 1",
    "double integrate x*y from x = 0 to y[0], y = 0 to 1",
    "double integrate x*y from x = 0 to (lambda: 1)(), y = 0 to 1",
    "double integrate x*y from x = 0 to 1, y = 0 to eval(1)",
    "double integrate x*y from x = 0 to 1, y = 0 to 1; print(1)",
    "double integrate x*y from x = 0 to 1, y = 0 to 1\nimport os",
    "integrate x*y from 0 to 1, 0 to 1 wrt x, __class__",
    "double integrate Symbol('x') from x = 0 to 1, y = 0 to 1",
]


@pytest.mark.parametrize("text", PAYLOADS)
def test_payloads_rejected_without_building(text: str, monkeypatch) -> None:
    _forbid_building(monkeypatch)
    with pytest.raises(MathSyntaxError):
        parse_safe_command(text)


# LaTeX multiple integrals reach the new commands since step 4B-3.
def test_latex_indefinite_double_integral() -> None:
    command = parse_safe_latex(r"\iint x y \, dx \, dy").value
    assert (command.operation, command.expression) == ("multi_integrate", x * y)
    assert (command.variables, command.multi_bounds, command.bounds) == ((x, y), (), None)
    # an antiderivative: x^2 y^2 / 4
    result = command.expression
    for variable in command.variables:
        result = integrate(result, variable)
    assert result == x**2 * y**2 / 4


def test_latex_definite_double_integral() -> None:
    command = parse_safe_latex(r"\int_{0}^{1} \int_{0}^{2} x y \, dx \, dy").value
    assert (command.operation, command.expression) == ("multi_integrate", x * y)
    assert (command.variables, command.multi_bounds) == ((x, y), ((0, 2), (0, 1)))  # inner dx: 0..2
    result = command.expression
    for variable, (lower, upper) in zip(command.variables, command.multi_bounds):
        result = integrate(result, (variable, lower, upper))
    assert result == 1  # (4/2) * (1/2)


# A single integral sign cannot reach the multiple-integral commands.
@pytest.mark.parametrize("latex", [
    r"\int_{0}^{1} x y \, dx \, dy",
    r"\int_{0}^{1, 0 to 2} x y \, dx \, dy",
    r"\int_{x = 0}^{1, y = 0 to 2} x y",
])
def test_malformed_single_latex_integrals_are_rejected(latex: str) -> None:
    with pytest.raises(MathSyntaxError):
        parse_safe_latex(latex)


# ---------------------------------------------------------------------------
# Request isolation
# ---------------------------------------------------------------------------

def test_requests_do_not_share_state() -> None:
    parts = {"L149": _sum_of_a(149), "L147": _sum_of_a(147), "U145": _sum_of_a(145)}
    full = ROUTES_300["plain command, named"]
    jobs = [
        (full.format(S="-1", **parts), _definite(z, (x, 75 * a, -1), (y, 0, 73 * a))),
        (full.format(S="--1", **parts), LimitExceededError),
        ("integrate x*y from x = 1/0 to 1, y = 0 to 2", UndefinedExpressionError),
        ("integrate x*y from x = 0 to y, y = 0 to x", MathSyntaxError),
        *EXACT.items(),
    ] * 8
    random.Random(4024).shuffle(jobs)

    def run(job):
        try:
            return parse_safe_command(job[0])
        except ValueError as exc:
            return type(exc)

    sequential = [run(job) for job in jobs]
    with ThreadPoolExecutor(max_workers=8) as pool:
        parallel = list(pool.map(run, jobs))
    assert sequential == parallel == [expected for _, expected in jobs]


# ---------------------------------------------------------------------------
# Secondary comparison with the old parser and solver order (harmless inputs)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "double integrate x*y from x = 0 to 1, y = 0 to 2",
    "double integrate x*y from x = 0 to 1, y = 0 to x",
    "triple integrate x*y*z from x = 0 to 1, y = 0 to 1 - x, z = 0 to 1 - x - y",
    "triple integrate 1 from x = 0 to 1, y = 0 to 2, z = 0 to x",
    "double integrate x + y from x = -1 to 1 and y = x to 2",
])
def test_named_order_agrees_with_old_solver(text: str) -> None:
    from mathbridge.parser.expression_parser import parse_math_input
    from mathbridge.solver.basic_solver import _order_multi_bounds

    new = parse_safe_command(text)
    old = _order_multi_bounds(parse_math_input(text))
    assert [(v, lo, up) for v, (lo, up) in zip(new.variables, new.multi_bounds)] == [tuple(item) for item in old]


# ---------------------------------------------------------------------------
# Adversarial inputs and fuzzing: isolated subprocess with timeout and CPU rlimit
# ---------------------------------------------------------------------------

_RUNNER = textwrap.dedent(
    """
    import json, resource, sys, time
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_SECONDS, CPU_SECONDS))
    sys.path.insert(0, REPO_ROOT)
    from mathbridge.parser.commands import parse_safe_command

    def check(command):
        names = command.variables
        if command.operation != "multi_integrate" or not command.multi_bounds:
            return "ok other"
        if len(names) != len(command.multi_bounds) or len(set(names)) != len(names) or not 2 <= len(names) <= 6:
            return "BAD SHAPE"
        for index, pair in enumerate(command.multi_bounds):
            if any(side.free_symbols & set(names[:index + 1]) for side in pair):
                return "BAD ORDER"
        return "ok definite"

    results = []
    for text in json.loads(sys.stdin.read()):
        start = time.perf_counter()
        try:
            outcome = check(parse_safe_command(text))
        except ValueError as exc:
            outcome = type(exc).__name__
        except Exception as exc:
            outcome = "UNEXPECTED " + type(exc).__name__ + ": " + str(exc)[:200]
        results.append([text, outcome, time.perf_counter() - start])
    legacy = {"mathbridge.parser.expression_parser", "mathbridge.parser.matrix_parser"} & set(sys.modules)
    print(json.dumps([results, sorted(legacy)]))
    """
)


def _run_isolated(texts: list[str], timeout: float = 120.0) -> list[list]:
    code = _RUNNER.replace("CPU_SECONDS", str(int(timeout))).replace("REPO_ROOT", repr(str(REPO_ROOT)))
    try:
        completed = subprocess.run(
            [sys.executable, "-I", "-c", code],
            input=json.dumps(texts), capture_output=True, text=True, timeout=timeout, check=False,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"Command parser did not finish within {timeout}s")
    assert completed.returncode == 0, completed.stderr[-2000:]
    results, legacy = json.loads(completed.stdout)
    assert legacy == []  # the old parser is never imported
    assert len(results) == len(texts)
    for text, outcome, seconds in results:
        assert not outcome.startswith(("UNEXPECTED", "BAD")), (text[:200], outcome)
        assert seconds < 2.0, (text[:200], seconds)
    return results


def test_adversarial_inputs_are_rejected_quickly() -> None:
    texts = [
        "multiple integrate 1 from " + ", ".join(["x = 0 to 1"] * 80),
        "multiple integrate 1 from " + " and ".join(["0 to 1"] * 80),
        "double integrate 1 from x = 0 to " + "(" * 200 + "y" + ")" * 200 + ", y = 0 to 1",
        "double integrate 1 from x = 0 to " + "-" * 400 + "y, y = 0 to 1",
        "double integrate 1 from x = 0 to " + "^".join(["y"] * 140) + ", y = 0 to 1",
        "double integrate 1 from x = 0 to " + "sin(" * 40 + "y" + ")" * 40 + ", y = 0 to 1",
        "double integrate 1 from " + "x = " * 200 + "0 to 1, y = 0 to 1",
        "double integrate 1 from x = 0 to 1, y = 0 to 1 wrt " + ",".join(["x"] * 400),
        "double integrate 1" + " dx" * 300 + " from 0 to 1, 0 to 1",
        "integrate 1 from " + ", ".join(f"{p} = 0 to {q}" for p, q in zip("abcxyz", "bcxyza")),  # 6-cycle
        "double integrate 1 from x = 0 to 9^9^9*y, y = 0 to 1",
        "double integrate 1 from x = 0 to (((y^100)^100)^100), y = 0 to 1",
    ]
    for text, outcome, _ in _run_isolated(texts):
        assert not outcome.startswith("ok"), text[:80]


def test_fuzz_random_words() -> None:
    rng = random.Random(4025)
    commands_ = ["double integrate", "triple integral of", "iint", "multiple integrate", "integrate", "int"]
    integrands = ["x*y", "x + y*z", "1", "sin(x)*y"] * 5 + ["x*ydx", "x*", "(x", "", "1/0", "2^101"]
    pairs = ["x = 0 to 1", "y = 0 to x", "x = y to 1", "z = 0 to x+y", "0 to 1", "0 to y", "y to 1", "(y) to 2",
             "x = 0*y to y-y", "y = 1/0 to 1", "e = 0 to 1", "z = -oo to oo", "y = 0 to 9^9^9", "x = 0 to", "z = 1 to a"]
    pairs += ["x = 0 to 1", "y = 0 to x", "z = 0 to x+y", "z = 1 to a", "0 to 1"] * 3  # enough valid inputs
    tails = [""] * 30 + ["dx dy", "dy dx", "dx dy dz", "wrt x, y", "wrt y, x", "wrt x", "dx", "dx dy wrt x, y"]
    texts = []
    for _ in range(4000):
        body = rng.choice([", ", ", ", " and ", " "]).join(rng.choice(pairs) for _ in range(rng.randint(1, 4)))
        texts.append(
            f"{rng.choice(commands_)} {rng.choice(integrands)} {rng.choice(tails)} from {body} {rng.choice(tails)}"
        )
    outcomes = [outcome for _, outcome, _ in _run_isolated(texts)]
    assert outcomes.count("ok definite") >= 50
    assert {"MathSyntaxError", "AmbiguousNotationError", "LimitExceededError",
            "UndefinedExpressionError"} <= set(outcomes)


def test_fuzz_mutated_characters() -> None:
    rng = random.Random(4026)
    seeds = list(EXACT)
    alphabet = "xyzde01=,+-*/^() \tθ∞.;_'fromtawnd"
    texts = []
    for _ in range(3000):
        chars = list(rng.choice(seeds))
        for _ in range(rng.randint(1, 4)):
            position = rng.randrange(len(chars))
            action = rng.randrange(3)
            if action == 0:
                chars[position] = rng.choice(alphabet)
            elif action == 1:
                chars.insert(position, rng.choice(alphabet))
            elif len(chars) > 1:
                del chars[position]
        texts.append("".join(chars))
    outcomes = [outcome for _, outcome, _ in _run_isolated(texts)]
    assert "ok definite" in outcomes and "MathSyntaxError" in outcomes
