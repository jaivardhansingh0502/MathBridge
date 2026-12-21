"""Task 02B-2 step 4B-1: safe indefinite multiple integrals in mathbridge/parser/commands.py.

Expected values are written by hand (SymPy constructors and antiderivatives derived on paper), never
produced by the code under test. Inputs that could be expensive run in an isolated subprocess with a
timeout and a CPU rlimit.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from sympy import Integer, Symbol, cos, diff, exp, integrate, oo, pi, simplify, sin, sqrt

from mathbridge.parser.commands import SafeCommand, parse_safe_command
from mathbridge.parser.limits import DEFAULT_LIMITS, LimitExceededError, ParserLimits, UndefinedExpressionError
from mathbridge.parser.tokenizer import AmbiguousNotationError, MathSyntaxError

REPO_ROOT = Path(__file__).resolve().parents[1]
x, y, z, w, u, v, t, r, theta = (Symbol(n) for n in ("x", "y", "z", "w", "u", "v", "t", "r", "theta"))


def _multi(expr, *variables) -> SafeCommand:
    return SafeCommand("multi_integrate", expression=expr, variables=variables)


def _definite(expr, *bounds) -> SafeCommand:
    """Bounds as (variable, lower, upper), innermost first (definite integrals: step 4B-2)."""
    return SafeCommand(
        "multi_integrate", expression=expr, variables=tuple(b[0] for b in bounds),
        multi_bounds=tuple((Integer(lo) if isinstance(lo, int) else lo, Integer(up) if isinstance(up, int) else up)
                           for _, lo, up in bounds),
    )


_BOX = _definite(x * y, (x, 0, 1), (y, 0, 2))


# ---------------------------------------------------------------------------
# Correctness: command words, differentials, 'wrt' lists, written order kept
# ---------------------------------------------------------------------------

CASES = {
    # definite with a command word (rejected as not supported yet before step 4B-2)
    "double integrate x*y from x = 0 to 1, y = 0 to 2": _BOX,
    # command words
    "double integrate x*y dx dy": _multi(x * y, x, y),
    "double integral x*y dx dy": _multi(x * y, x, y),
    "double integral of x*y dx dy": _multi(x * y, x, y),
    "DOUBLE   Integrate x*y dx dy": _multi(x * y, x, y),
    "iint x*y dx dy": _multi(x * y, x, y),
    "triple integrate x*y*z dx dy dz": _multi(x * y * z, x, y, z),
    "triple integral of x*y*z wrt x, y, z": _multi(x * y * z, x, y, z),
    "iiint x + y + z dx dy dz": _multi(x + y + z, x, y, z),
    "quadruple integrate x*y*z*w dx dy dz dw": _multi(x * y * z * w, x, y, z, w),
    "iiiint 1 dw dx dy dz": _multi(Integer(1), w, x, y, z),
    "multiple integrate x*y dx dy": _multi(x * y, x, y),
    "multiple integral of u*v*w*x*y dx dy dw dv du": _multi(u * v * w * x * y, x, y, w, v, u),
    # plain 'integrate' with two or more differentials or a 'wrt' list
    "integrate x*y dx dy": _multi(x * y, x, y),
    "integral of x*sin(y) dx dy": _multi(x * sin(y), x, y),
    "int x*y wrt x, y": _multi(x * y, x, y),
    "integrate x*y with respect to y, x": _multi(x * y, y, x),
    "integrate x*y*z dx dy dz": _multi(x * y * z, x, y, z),
    # written order is the integration order (innermost first), never sorted
    "double integrate x*y dy dx": _multi(x * y, y, x),
    "triple integrate x*y*z dz dy dx": _multi(x * y * z, z, y, x),
    "triple integrate x*y*z wrt z, x, y": _multi(x * y * z, z, x, y),
    # spacing, brackets, multi-letter names in 'wrt'
    "double integrate (x*y)dx dy": _multi(x * y, x, y),
    "double integrate (x + y)dx  dy": _multi(x + y, x, y),
    "double integrate x*y\tdx\tdy": _multi(x * y, x, y),
    "double integrate r*cos(theta) wrt r, theta": _multi(r * cos(theta), r, theta),
    # variables that do not appear in the integrand are allowed (a constant integrand)
    "double integrate 1 dx dy": _multi(Integer(1), x, y),
    "double integrate 2*x dx dt": _multi(2 * x, x, t),
    "double integrate exp(x + y) dx dy": _multi(exp(x + y), x, y),
    "double integrate sqrt(x)*y dx dy": _multi(sqrt(x) * y, x, y),
}


@pytest.mark.parametrize("text", list(CASES))
def test_multiple_integrals(text: str) -> None:
    assert parse_safe_command(text) == CASES[text]


def test_result_is_immutable() -> None:
    import dataclasses

    command = parse_safe_command("double integrate x*y dx dy")
    assert isinstance(command.variables, tuple)
    with pytest.raises(dataclasses.FrozenInstanceError):
        command.variables = (y, x)  # type: ignore[misc]


# Antiderivatives derived by hand; integrating the parsed command in its own order must give them.
SEMANTICS = {
    "double integrate x*y dx dy": x**2 * y**2 / 4,
    "triple integrate x*y*z dx dy dz": x**2 * y**2 * z**2 / 8,
    "double integrate 2*x dx dy": x**2 * y,
    "double integrate 6*x*y^2 dx dy": x**2 * y**3,
    "double integrate exp(x + y) dx dy": exp(x + y),
    "double integrate cos(x)*cos(y) dy dx": sin(x) * sin(y),
    "iint 1 dx dy": x * y,
    # inner integral over x gives x^2*cos(y)/2; the outer one over y gives x^2*sin(y)/2
    "double integrate x*cos(y) dx dy": x**2 * sin(y) / 2,
}


@pytest.mark.parametrize("text", list(SEMANTICS))
def test_integration_in_parsed_order(text: str) -> None:
    command = parse_safe_command(text)
    result = command.expression
    for variable in command.variables:
        result = integrate(result, variable)
    assert simplify(result - SEMANTICS[text]) == 0
    # independent check: differentiating the hand-derived result recovers the integrand
    assert simplify(diff(SEMANTICS[text], *command.variables) - command.expression) == 0


def test_order_is_preserved_not_sorted() -> None:
    forward = parse_safe_command("integrate x*y*z dx dy dz").variables
    backward = parse_safe_command("integrate x*y*z dz dy dx").variables
    assert forward == (x, y, z)
    assert backward == (z, y, x)


# ---------------------------------------------------------------------------
# Single integrals are unchanged
# ---------------------------------------------------------------------------

SINGLE = {
    "integrate x*y dx": SafeCommand("integrate", expression=x * y, variables=(x,)),
    "integrate x*y wrt y": SafeCommand("integrate", expression=x * y, variables=(y,)),
    "integrate x^2 from 0 to 1 dx": SafeCommand("integrate", expression=x**2, variables=(x,), bounds=(Integer(0), Integer(1))),
    "int sin(x)": SafeCommand("integrate", expression=sin(x), variables=(x,)),
}


@pytest.mark.parametrize("text", list(SINGLE))
def test_single_integrals_unchanged(text: str) -> None:
    assert parse_safe_command(text) == SINGLE[text]


# ---------------------------------------------------------------------------
# Rejections (approved decisions: explicit variables, exact count, no guessing)
# ---------------------------------------------------------------------------

REJECTED = {
    # no variables: never guessed (the old parser picked them itself)
    "double integrate x*y": (AmbiguousNotationError, "integration variables"),
    "triple integrate x*y*z": (AmbiguousNotationError, "integration variables"),
    "iint x": (AmbiguousNotationError, "integration variables"),
    # count must match the command word
    "double integrate x*y dx dy dz": (MathSyntaxError, "exactly 2"),
    "double integrate x*y dx": (MathSyntaxError, "exactly 2"),
    "triple integrate x*y wrt x, y": (MathSyntaxError, "exactly 3"),
    "quadruple integrate x dx dy dz": (MathSyntaxError, "exactly 4"),
    "multiple integrate x dx": (MathSyntaxError, "at least 2"),
    "multiple integrate x wrt x": (MathSyntaxError, "at least 2"),
    # repeated or invalid variables
    "double integrate x*y wrt x, x": (MathSyntaxError, "only once"),
    "integrate x*y dx dx": (MathSyntaxError, "only once"),
    "double integrate x*y wrt x, 2": (MathSyntaxError, "single name"),
    "double integrate x*y wrt x, x*y": (MathSyntaxError, "single name"),
    "double integrate x*y wrt x,": (MathSyntaxError, "variable is missing"),
    "double integrate x*y wrt x, pi": (MathSyntaxError, "single name"),
    "iint e^x dx de": (MathSyntaxError, "single name"),
    # variables given twice
    "double integrate x*y dx dy wrt x, y": (AmbiguousNotationError, "once"),
    "integrate x*y dx dy wrt x": (AmbiguousNotationError, "once"),
    # definite: one bound pair for two variables
    "double integrate x*y dx dy from 0 to 1": (MathSyntaxError, "exactly 2 bound pairs, got 1"),
    "integrate x*y from 0 to 1 dx dy": (MathSyntaxError, "1 bound pair but 2 integration variables"),
    "integrate x*y wrt x, y from 0 to 1": (MathSyntaxError, "1 bound pair but 2 integration variables"),
    # other clauses, equations, missing integrand
    "double integrate x*y dx dy as x -> 0": (MathSyntaxError, "double integrate"),
    "double integrate x*y = 5 dx dy": (MathSyntaxError, "="),
    "double integrate dx dy": (MathSyntaxError, "integrand is missing"),
    "double integrate": (MathSyntaxError, "after the command word is missing"),
    # differentials glued to the integrand or inside it are not split off
    "double integrate x*ydx dy": (MathSyntaxError, "exactly 2"),
    "double integrate x dx*y dy": (MathSyntaxError, "exactly 2"),
}


@pytest.mark.parametrize("text", list(REJECTED))
def test_rejected(text: str) -> None:
    error, message = REJECTED[text]
    with pytest.raises(error, match=message):
        parse_safe_command(text)


# Plain 'integrate' with several bound pairs is a definite multiple integral, as with 'double integrate
# ... from ...' (before step 4B-2 all of these were "not supported yet"). Strings are error messages.
_SAY_WHICH = "Say which variable each bound belongs to"
_MIXED = "Name every bound or none"
PLAIN_BOUND_LISTS = {
    "integrate x*y from x = 0 to 1, y = 0 to 2": _BOX,
    "integrate x*y from 0 to 1, 0 to 2": _SAY_WHICH,
    "integrate x*y from x = 0 to 1 and y = 0 to 2": _BOX,
    "integrate x*y from x = 0 to 1 AND y = 0 to 2": _BOX,
    "integral of x*y*z from x = 0 to 1, y = 0 to 2, z = 0 to 3":
        _definite(x * y * z, (x, 0, 1), (y, 0, 2), (z, 0, 3)),
    "INT x*y from x = 0 to y, y = 0 to 1": _definite(x * y, (x, 0, y), (y, 0, 1)),
    "integrate x*y from x = 0 to 1, y = 0 to 2 dx dy": _BOX,
    "integrate x*y from x = 0 to 1, y = 0 to 2 wrt x, y": _BOX,
    "integrate x*y from x = -1 to max(1, 2), y = 0 to 2": _definite(x * y, (x, -1, 2), (y, 0, 2)),
    "integrate x*y from x = 0 to 1,y = 0 to 2": _BOX,
    "integrate x*y from 0 to 1, y+1 to 2": _SAY_WHICH,  # plain lower bound that is an expression, not a bare name
    "integrate x*y from theta = 0 to pi, r = 0 to 1": _definite(x * y, (theta, 0, pi), (r, 0, 1)),
    "integrate x*y from x = 0 to 1, 0 to 2": _MIXED,  # complete pairs, but only one is named
    "integrate x*y\tfrom x = 0 to 1 ,\ty = 0 to 2": _BOX,
}


@pytest.mark.parametrize("text", list(PLAIN_BOUND_LISTS))
def test_plain_command_bound_lists(text: str) -> None:
    expected = PLAIN_BOUND_LISTS[text]
    if isinstance(expected, SafeCommand):
        assert parse_safe_command(text) == expected
        return
    with pytest.raises(AmbiguousNotationError) as info:
        parse_safe_command(text)
    assert str(info.value).startswith(expected)


# Single definite integrals and their existing errors are unchanged by the bound-list check.
SINGLE_DEFINITE = {
    "integrate x from 0 to max(1, 2)": SafeCommand("integrate", expression=x, variables=(x,), bounds=(Integer(0), Integer(2))),
    "integrate x*y from 0 to 1 dx": SafeCommand("integrate", expression=x * y, variables=(x,), bounds=(Integer(0), Integer(1))),
    "integrate x*y dy from 0 to 2": SafeCommand("integrate", expression=x * y, variables=(y,), bounds=(Integer(0), Integer(2))),
    "integrate x from 0 to 1 wrt x": SafeCommand("integrate", expression=x, variables=(x,), bounds=(Integer(0), Integer(1))),
}


@pytest.mark.parametrize("text", list(SINGLE_DEFINITE))
def test_single_definite_integrals_unchanged(text: str) -> None:
    assert parse_safe_command(text) == SINGLE_DEFINITE[text]


# Incomplete or malformed bound pairs are not classified as multiple-bound attempts: they keep the
# single-integral syntax error they had before the bound-list check was added.
SINGLE_USAGE = "Use 'integrate <expr> [dx] [from <lower> to <upper>]' or '... wrt x'"
MALFORMED_BOUND_LISTS = [
    "integrate x from 0 to 1, y to 2",  # bare name: a named pair missing '= <lower>'
    "integrate x*y from x = 0 to 1, y to 2",
    "integrate x from 0 to 1, to 2",  # empty lower bound
    "integrate x from 0 to 1, y = to 2",  # name without a value
    "integrate x from 0 to , 0 to 2",  # empty upper bound
    "integrate x from to 1, 0 to 2",  # empty first lower bound
    "integrate x from x = 0 to 1, y = 0 to",  # empty last upper bound
    "integrate x from 0 to 1,, 0 to 2",  # two separators
    "integrate x from 0 to 1 and, 0 to 2",  # ',' and 'and' together
    "integrate x from 0 to 1, 0 and 1 to 2",  # second separator inside a pair
    "integrate x from x = 0 to y = 1, y = 0 to 2",  # '=' in an upper bound
    "integrate x from 2 = 0 to 1, y = 0 to 2",  # a number is not a name
    "integrate x from x = 0 = 1 to 1, y = 0 to 2",  # two '='
    "integrate x from x == 0 to 1, y = 0 to 2",
    "integrate x from 0 to 1, 0 to 2 from 0 to 3",  # a second 'from'
    "integrate x from 0 to 1, 0 to 2 as x",  # another clause
    "integrate x wrt x from 0 to 1, 0 to 2",  # 'wrt' before the bounds
    "integrate x from 0 to 1 to 2",  # no separator
]


@pytest.mark.parametrize("text", MALFORMED_BOUND_LISTS)
def test_malformed_bound_lists_keep_single_integral_error(text: str) -> None:
    with pytest.raises(MathSyntaxError) as info:
        parse_safe_command(text)
    assert str(info.value) == SINGLE_USAGE


@pytest.mark.parametrize("text, message", [
    ("integrate x from 0 to 1 to 2", "Use 'integrate <expr>"),  # no ',' or 'and': not a bound list
    ("integrate x from 0 to 1, 2", "Commas are only allowed"),  # one 'to': not a bound list
    ("integrate x from x = 0 to 1", "'=' is not allowed"),  # named single bound: step 4B-2
    ("integrate x from 0 to band to 2", "Use 'integrate <expr>"),  # 'band' is not the word 'and'
    ("integrate x from 0 to sand y to 2", "Use 'integrate <expr>"),  # 'sand' is not the word 'and'
])
def test_other_definite_errors_unchanged(text: str, message: str) -> None:
    with pytest.raises(MathSyntaxError, match=message):
        parse_safe_command(text)


# ---------------------------------------------------------------------------
# Bound-list classification matrix (reviewed rows A-I). A plain integral is a definite multiple
# integral (an exact result, or its own PE error) only if it has two or more complete bound pairs whose
# names follow the variable rules and whose bounds pass the safe grammar. Anything else
# keeps its single-integral error: the usage hint (SU) or the specific parse error (PE).
# ---------------------------------------------------------------------------

_ONE_FOR_TWO = "2 bound pairs but 1 integration variable"
_BARE_Y = "A bare variable as a lower bound is ambiguous; write 'y = <lower> to <upper>'"
_SELF_X = "PE:The bounds of x must not contain x"
_I = "integrate x*y "
MATRIX = {
    # A: complete multiple-bound attempts
    "A1 named pairs": (_I + "from x = 0 to 1, y = 0 to 2", _BOX),
    "A2 plain pairs": (_I + "from 0 to 1, 0 to 2", "PE:" + _SAY_WHICH),
    "A3 'and' separator": (_I + "from x = 0 to 1 and y = 0 to 2", _BOX),
    "A3 'AND' separator": (_I + "from x = 0 to 1 AND y = 0 to 2", _BOX),
    "A4 three pairs": (_I + "from x = 0 to 1, y = 0 to 2, z = 0 to 3", _definite(x * y, (x, 0, 1), (y, 0, 2), (z, 0, 3))),
    "A5 dependent bounds": (_I + "from x = 0 to y, y = 0 to 1", _definite(x * y, (x, 0, y), (y, 0, 1))),
    "A6 expression lower": (_I + "from 0 to 1, y+1 to 2", "PE:" + _SAY_WHICH),
    "A6 bracketed name lower": (_I + "from 0 to 1, (y) to 2", "PE:" + _SAY_WHICH),
    "A7 mixed named/plain": (_I + "from x = 0 to 1, 0 to 2", "PE:" + _MIXED),
    "A8 longer names": (_I + "from theta = 0 to pi, r = 0 to 1", _definite(x * y, (theta, 0, pi), (r, 0, 1))),
    "A8 indexed names": (_I + "from x1 = 0 to 1, x_2 = 0 to 2", _definite(x * y, (Symbol("x1"), 0, 1), (Symbol("x_2"), 0, 2))),
    "A9 duplicate name": (_I + "from x = 0 to 1, x = 0 to 2", "PE:Each integration variable may appear only once"),
    "A10 undefined value": (_I + "from x = 1/0 to 1, y = 0 to 2", "UNDEFINED"),
    "A10 huge value": (_I + "from x = 9^9^9 to 1, y = 0 to 2", "LIMIT:max_exponent"),  # static guard, not evaluated
    "A10 infinite bounds": (_I + "from x = -oo to oo, y = 0 to 2", _definite(x * y, (x, -oo, oo), (y, 0, 2))),
    "A11 seven pairs": (_I + "from " + ", ".join(f"{n} = 0 to 1" for n in "abcfghk"), "LIMIT:max_integral_order"),
    "A constant lower": ("integrate x from 0 to 1, pi to 2", "PE:" + _SAY_WHICH),  # pi is not a bare variable
    "A constant e lower": ("integrate x from e to 3, 0 to 2", "PE:" + _SAY_WHICH),
    # B: missing pair components
    "B1 bare name lower (Codex)": ("integrate x from 0 to 1, y to 2", "SU"),
    "B2 bare name after named": ("integrate x*y from x = 0 to 1, y to 2", "SU"),
    "B3 empty lower": ("integrate x from 0 to 1, to 2", "SU"),
    "B4 name without value": ("integrate x from 0 to 1, y = to 2", "SU"),
    "B5 empty upper": ("integrate x from 0 to , 0 to 2", "SU"),
    "B5 empty first lower": ("integrate x from to 1, 0 to 2", "SU"),
    "B6 empty last upper": ("integrate x from x = 0 to 1, y = 0 to", "SU"),
    "B7 empty name": ("integrate x from = 0 to 1, y = 0 to 2", "SU"),
    # C: malformed lower bounds and names
    "C1 'y+' lower (Codex)": ("integrate x from 0 to 1, y+ to 2", "SU"),
    "C2 'y+' first lower": ("integrate x from y+ to 1, 0 to 2", "SU"),
    "C3 malformed named value": ("integrate x from x = 0+ to 1, y = 0 to 2", "SU"),
    "C4 leading operator": ("integrate x from 0 to 1, *0 to 2", "SU"),
    "C4 empty brackets": ("integrate x from 0 to 1, () to 2", "SU"),
    "C5 number as name": ("integrate x from 2 = 0 to 1, y = 0 to 2", "SU"),
    "C6 function as name": ("integrate x from sin = 0 to 1, y = 0 to 2", "SU"),
    "C6 constant e as name": ("integrate x from e = 0 to 1, y = 0 to 2", "SU"),
    "C6 constant I as name": ("integrate x from I = 0 to 1, y = 0 to 2", "SU"),
    "C6 constant pi as name": ("integrate x from x = 0 to 1, pi = 0 to 2", "SU"),
    "C6 product as name": ("integrate x from xy = 0 to 1, y = 0 to 2", "SU"),
    "C6 bracketed name": ("integrate x from (x) = 0 to 1, y = 0 to 2", "SU"),
    "C6 differential as name": ("integrate x from dx = 0 to 1, y = 0 to 2", "SU"),
    "C6 unknown word as name": ("integrate x from foo = 0 to 1, y = 0 to 2", "SU"),
    "C7 bare parameter lower": ("integrate x from 0 to 1, a to 2", "SU"),  # provisional: ambiguous
    "C7 bare first lower": ("integrate x from a to 1, 0 to 2", "SU"),
    "C7 bare multi-letter lower": ("integrate x from 0 to 1, theta to 2", "SU"),
    # D: malformed upper bounds
    "D1 'y+' upper": ("integrate x from x = 0 to y+, y = 0 to 2", "SU"),
    "D1 '1 +' last upper": ("integrate x from x = 0 to 1, y = 0 to 2 +", "SU"),
    "D2 differential mid-list": ("integrate x from x = 0 to 1 dx, y = 0 to 2 dy", "SU"),
    "D3 glued differential": ("integrate x from x = 0 to 1, y = 0 to 2dx dy", "SU"),
    "D4 '=' in upper": ("integrate x from x = 0 to y = 1, y = 0 to 2", "SU"),
    "D unknown function upper": ("integrate x from x = 0 to foo(1), y = 0 to 2", "SU"),
    # E: separators and equalities
    "E1 two commas": ("integrate x from 0 to 1,, 0 to 2", "SU"),
    "E2 comma and 'and'": ("integrate x from 0 to 1 and, 0 to 2", "SU"),
    "E3 separator inside pair": ("integrate x from 0 to 1, 0 and 1 to 2", "SU"),
    "E4 no separator": ("integrate x from 0 to 1 to 2", "SU"),
    "E5 semicolon": ("integrate x from 0 to 1; 0 to 2", "SU"),
    "E6 'band' is not 'and'": ("integrate x from 0 to band to 2", "SU"),
    "E6 'sand' is not 'and'": ("integrate x from 0 to sand y to 2", "SU"),
    "E6 'andy' is not 'and'": ("integrate x from 0 to 1 andy = 0 to 2", "SU"),
    "E7 '=='": ("integrate x from x == 0 to 1, y = 0 to 2", "SU"),
    "E7 two '='": ("integrate x from x = 0 = 1 to 1, y = 0 to 2", "SU"),
    "E8 '<='": ("integrate x from x <= 0 to 1, y = 0 to 2", "SU"),
    "E9 'and' as name": ("integrate x from and = 0 to 1, y = 0 to 2", "SU"),
    "E 'and' in first lower": ("integrate x from 0 and 1 to 2, 0 to 1", "SU"),
    "E 'and' in last upper": ("integrate x from 0 to 1, 0 to 2 and 3", "SU"),
    "E comma in last upper": ("integrate x from 0 to 1, 0 to 2, 3", "SU"),
    # G: malformed single-integral shapes
    "G3 second 'from'": ("integrate x from 0 to 1, 0 to 2 from 0 to 3", "SU"),
    "G3 other clause": ("integrate x from 0 to 1, 0 to 2 as x", "SU"),
    "G3 'wrt' first": ("integrate x wrt x from 0 to 1, 0 to 2", "SU"),
    "G4 'to' inside brackets": ("integrate x from (0 to 1), (0 to 2)", "SU"),
    "G5 unclosed bracket": ("integrate x from 0 to (1, 0 to 2", "PE:Unclosed '('"),
    "G5 unmatched bracket": ("integrate x from 0 to 1, (0)) to 2", "PE:Unmatched ')'"),
    # H: commas and 'and' inside brackets
    "H1 comma in upper function": (_I + "from x = -1 to max(1, 2), y = 0 to 2", _definite(x * y, (x, -1, 2), (y, 0, 2))),
    "H2 comma in lower function": (_I + "from x = max(0, 1) to 2, y = 0 to 1", _definite(x * y, (x, 1, 2), (y, 0, 1))),
    "H3 nested function commas": (_I + "from x = 0 to max(1, min(2, 3)), y = 0 to 2", _definite(x * y, (x, 0, 2), (y, 0, 2))),
    "H 'and' inside brackets": ("integrate x from 0 to (1 and 2), 0 to 3", "SU"),  # 'and' is not maths
    # I: optional differentials and 'wrt'
    "I1 trailing dx dy": (_I + "from x = 0 to 1, y = 0 to 2 dx dy", _BOX),
    "I2 trailing wrt": (_I + "from x = 0 to 1, y = 0 to 2 wrt x, y", _BOX),
    "I2 'with respect to'": (_I + "from x = 0 to 1, y = 0 to 2 with respect to x, y", _BOX),
    "I3 one differential": (_I + "from x = 0 to 1, y = 0 to 2 dx", "PE:" + _ONE_FOR_TWO),
    "I4 differentials and wrt": (_I + "from x = 0 to 1, y = 0 to 2 dx dy wrt x, y", "PE:'dx' looks like a differential"),
    "I5 malformed + wrt list": ("integrate x from 0 to 1, y to 2 wrt x, y", "PE:" + _BARE_Y),
    "I6 differentials as upper": ("integrate x from x = 0 to 1, y = 0 to dx dy", "PE:The upper bound is missing"),
    "I7 command word": ("double integrate x from 0 to 1, y to 2", "PE:" + _BARE_Y),
    "I8 single wrt after list": (_I + "from x = 0 to 1, y = 0 to 2 wrt x", "PE:" + _ONE_FOR_TWO),
    "I9 differentials before bounds": (_I + "dx dy from x = 0 to 1, y = 0 to 2", _BOX),
    "I9 one differential before bounds": (_I + "dx from x = 0 to 1, y = 0 to 2", "PE:" + _ONE_FOR_TWO),
    # J: the integrand is syntax-checked too (never built or evaluated)
    "J1 malformed integrand": ("integrate x+ from x = 0 to 1, y = 0 to 2", "SU"),
    "J2 payload integrand": ("integrate __import__ from x = 0 to 1, y = 0 to 2", "SU"),
    "J3 equation integrand": ("integrate x = 1 from x = 0 to 1, y = 0 to 2", "SU"),
    "J4 malformed integrand + 2 differentials": ("integrate x+ dx dy from x = 0 to 1, y = 0 to 2", "PE:The expression ended unexpectedly"),
    "J5 undefined integrand": ("integrate 1/0 from x = 0 to 1, y = 0 to 2", "UNDEFINED"),
    # existing tokenizer rule: short words split into variables, so 'ydx' would be y*d*x: rejected here
    "J6 glued letters integrand": ("integrate x*ydx from x = 0 to 1, y = 0 to 2", "PE:'dx' looks like a differential"),
    "J6 differential-only integrand": ("integrate dx from x = 0 to 1, y = 0 to 2", "SU"),
}


def _outcome(text: str) -> str:
    try:
        parse_safe_command(text)
    except LimitExceededError as exc:
        return "LIMIT:" + exc.limit_name
    except UndefinedExpressionError:
        return "UNDEFINED"
    except MathSyntaxError as exc:
        message = str(exc)
        if message == SINGLE_USAGE:
            return "SU"
        return "PE:" + message
    return "OK"


@pytest.mark.parametrize("case", list(MATRIX))
def test_bound_list_matrix(case: str) -> None:
    text, expected = MATRIX[case]
    if isinstance(expected, SafeCommand):
        assert parse_safe_command(text) == expected
        return
    outcome = _outcome(text)
    if expected.startswith("PE:"):
        assert outcome.startswith(expected), (text, outcome)
    else:
        assert outcome == expected, (text, outcome)


# F: valid single definite integrals are unchanged (exact results).
SINGLE_MATRIX = {
    "integrate x^2 dx from 0 to 1": (x**2, x, (Integer(0), Integer(1))),
    "integrate x^2 from 0 to 1 dx": (x**2, x, (Integer(0), Integer(1))),
    "integrate x from 0 to max(1, 2)": (x, x, (Integer(0), Integer(2))),
    "integrate x from 1/2 to 3 wrt x": (x, x, (Integer(1) / 2, Integer(3))),
    "integrate x*y dy from 0 to x": (x * y, y, (Integer(0), x)),
    "integrate x FROM 1 TO 2": (x, x, (Integer(1), Integer(2))),
    "integrate x from y to 2": (x, x, (y, Integer(2))),  # bare-name rule applies to bound lists only
}


@pytest.mark.parametrize("text", list(SINGLE_MATRIX))
def test_single_definite_matrix(text: str) -> None:
    expr, variable, bounds = SINGLE_MATRIX[text]
    assert parse_safe_command(text) == SafeCommand("integrate", expression=expr, variables=(variable,), bounds=bounds)


@pytest.mark.parametrize("text, message", [
    ("integrate x from 0 to 1, 2", "Commas are only allowed"),  # one 'to': not a bound list
    ("integrate x from x = 0 to 1", "'=' is not allowed"),  # named single bound: step 4B-2
])
def test_single_definite_errors_matrix(text: str, message: str) -> None:
    with pytest.raises(MathSyntaxError, match=message):
        parse_safe_command(text)


def test_single_definite_bounds_are_still_built() -> None:
    from mathbridge.parser.limits import UndefinedExpressionError

    with pytest.raises(UndefinedExpressionError):  # single integrals are built and checked as before
        parse_safe_command("integrate x from 0 to 1/0")


# Resource limits found while classifying propagate; they are not turned into syntax errors.
LIMIT_MATRIX = {
    "integrate x from x = " + "1" * 60 + " to 1, y = 0 to 2": "max_number_digits",
    "integrate x from x = 0 to 1, y = 0 to " + "9" * 60: "max_number_digits",
    "integrate x from x = " + "(" * 35 + "1" + ")" * 35 + " to 1, y = 0 to 2": "max_depth",
    "integrate x from x = 0 to 1, y = 0 to 2^" + "1" * 51: "max_number_digits",
}


@pytest.mark.parametrize("text", list(LIMIT_MATRIX))
def test_bound_list_limits_propagate(text: str) -> None:
    with pytest.raises(LimitExceededError) as info:
        parse_safe_command(text)
    assert info.value.limit_name == LIMIT_MATRIX[text]


def test_bound_list_shares_one_token_budget() -> None:
    limit = DEFAULT_LIMITS.max_tokens  # 300
    # integrand z (1) + x (1) + lower (147) + 1 (1) + y (1) + 0 (1) + upper (147) = 299 tokens
    lower, upper = _sum_of_x(147), _sum_of_x(147)
    assert _outcome(f"integrate z from x = {lower} to 1, y = 0 to {upper}") == _SELF_X
    # '-1' adds one token: exactly 300 is within the budget (the error is about x, not the limit;
    # accepted inputs at exactly 300 tokens: test_parser_definite_multi_integral.py)
    assert 1 + 1 + 147 + 2 + 1 + 1 + 147 == limit
    assert _outcome(f"integrate z from x = {lower} to -1, y = 0 to {upper}") == _SELF_X
    # '--1' adds another: 301 is rejected, though every single part fits
    assert _outcome(f"integrate z from x = {lower} to --1, y = 0 to {upper}") == "LIMIT:max_tokens"
    # the integrand shares the same budget
    assert _outcome(f"integrate z+z from x = {lower} to -1, y = 0 to {upper}") == "LIMIT:max_tokens"
    small = ParserLimits(max_tokens=7)  # z, x, 0, 1, y, 0, 2 = 7 tokens
    assert parse_safe_command("integrate z from x = 0 to 1, y = 0 to 2", small) == _definite(z, (x, 0, 1), (y, 0, 2))
    with pytest.raises(LimitExceededError):
        parse_safe_command("integrate z from x = 0 to 1, y = 0 to -2", small)


def test_bound_list_classification_never_builds_or_evaluates(monkeypatch) -> None:
    from mathbridge.parser import builder, commands

    def forbidden(*_args, **_kwargs):
        raise AssertionError("classification must not build or evaluate")

    monkeypatch.setattr(commands, "parse_safe_expression", forbidden)
    monkeypatch.setattr(builder, "build", forbidden)
    for text in (_I + "from x = 1/0 to 1, y = 0 to 2", "integrate 1/0 from x = 2^100 to oo, y = 0^-1 to 2"):
        assert _outcome(text) == "UNDEFINED"
    for text in ("integrate 9^9^9 from x = 0 to 1, y = 0 to 2", _I + "from x = (2^100)^100 to 1, y = 0 to 2"):
        assert _outcome(text).startswith("LIMIT:")  # static guards reject without building


def test_bound_list_adversarial_inputs_are_fast() -> None:
    texts = [
        "integrate x from " + ", ".join(["0 to 1"] * 140),
        "integrate x from " + " and ".join(["0 to 1"] * 110),
        "integrate x from " + ", ".join([f"x{i} = 0 to 1" for i in range(70)]),
        "integrate x from 0 to 1" + ", 0 to 1" * 100 + ", y+ to 2",
        "integrate x from 0 to 1" + ",," * 300 + " 0 to 2",
        "integrate x from " + "x = " * 200 + "0 to 1, y = 0 to 2",
        "integrate x from 0 to 1, " + "(" * 29 + "0" + ")" * 29 + " to 2",
        "integrate x from 0 to 1, 0 to " + "max(" * 14 + "1" + ", 2)" * 14,
        "integrate x from 0 to 1, 0 to 2" + " dx" * 300,
        "integrate x from 0 to 1, 0 to 2 wrt " + ", ".join(["x"] * 300),
        "integrate x from __import__('os') = 0 to 1, y = 0 to 2",
        "integrate x from x = 0 to 1, y.real = 0 to 2",
        "integrate x from x = 0 to (lambda: 1)(), y = 0 to 2",
        "integrate x from 0 to 1, 0 to " + "^".join(["2"] * 140),
        "integrate x from 0 to 1, 0 to " + "-" * 250 + "1",
        "integrate " + "^".join(["x"] * 140) + " from 0 to 1, 0 to 2",
    ]
    for text, outcome, seconds in _run_isolated(texts):
        assert not outcome.startswith(("UNEXPECTED", "BAD")), (text[:80], outcome)
        assert outcome != "ok", text[:80]
        assert seconds < 2.0, (text[:80], seconds)


# ---------------------------------------------------------------------------
# Resource limits for definite multiple integrals (Codex findings 1-3), on every route:
# plain bound list, plain single pair + differentials/'wrt', command words, leading 'wrt'.
# ---------------------------------------------------------------------------

def _budget_base(lower_tokens: int = 147, upper_tokens: int = 145) -> tuple[str, str]:
    return _sum_of_x(lower_tokens), _sum_of_x(upper_tokens)


# integrand z (1) + x (1) + lower (147) + -1 (2) + y (1) + 0 (1) + upper (145) = 298 tokens
_BOUNDS_298 = "from x = {L} to -1, y = 0 to {U}"
BUDGET_CASES = {
    # (template, expected): every explicit variable costs one token in the same budget
    # within the budget, the structure is checked next (x is in its own bounds: _SELF_X)
    "trailing dx: 299": ("integrate z " + _BOUNDS_298 + " dx", "PE:" + _ONE_FOR_TWO + "; give one '<lower> to <upper>' pair per variable"),
    "trailing dx dy: 300": ("integrate z " + _BOUNDS_298 + " dx dy", _SELF_X),
    "trailing dx dy dz: 301": ("integrate z " + _BOUNDS_298 + " dx dy dz", "LIMIT:max_tokens"),
    "trailing wrt x, y: 300": ("integrate z " + _BOUNDS_298 + " wrt x, y", _SELF_X),
    "trailing wrt x, y, z: 301": ("integrate z " + _BOUNDS_298 + " wrt x, y, z", "LIMIT:max_tokens"),
    "head dx dy: 300": ("integrate z dx dy " + _BOUNDS_298, _SELF_X),
    "head dx dy dz: 301": ("integrate z dx dy dz " + _BOUNDS_298, "LIMIT:max_tokens"),
    "command double dx dy: 300": ("double integrate z " + _BOUNDS_298 + " dx dy", _SELF_X),
    "command triple dx dy dz: 301": ("triple integrate z " + _BOUNDS_298 + " dx dy dz", "LIMIT:max_tokens"),
    "command leading wrt x, y: 300": ("double integrate z wrt x, y " + _BOUNDS_298, _SELF_X),
    "command leading wrt x, y, z: 301": ("triple integrate z wrt x, y, z " + _BOUNDS_298, "LIMIT:max_tokens"),
    "larger integrand: 301": ("integrate z+z " + _BOUNDS_298 + " dx", "LIMIT:max_tokens"),
}


@pytest.mark.parametrize("case", list(BUDGET_CASES))
def test_budget_covers_every_part_on_every_route(case: str) -> None:
    template, expected = BUDGET_CASES[case]
    lower, upper = _budget_base()
    assert _outcome(template.format(L=lower, U=upper)) == expected


@pytest.mark.parametrize("text, expected", [
    ("integrate z from x = 0 to 1, y = 0 to 2 dx dy", "OK"),  # 7 + 2 = 9 tokens
    ("integrate z from x = 0 to 1, y = 0 to 2 dx dy dz", "LIMIT:max_tokens"),  # 10
    ("integrate z from x = 0 to 1, y = 0 to 2 wrt x, y", "OK"),
    ("double integrate z wrt x, y from x = 0 to 1, y = 0 to -2", "LIMIT:max_tokens"),
    ("integrate z dx dy from 0 to 1", "PE:1 bound pair but 2 integration variables"),  # one pair + 2 differentials: 5 tokens
])
def test_budget_with_custom_limit(text: str, expected: str) -> None:
    small = ParserLimits(max_tokens=9)
    try:
        parse_safe_command(text, small)
        outcome = "OK"
    except LimitExceededError as exc:
        outcome = "LIMIT:" + exc.limit_name
    except MathSyntaxError as exc:
        outcome = "PE:" + str(exc)
    assert outcome.startswith(expected) if expected.startswith("PE:") else outcome == expected


_DEEP = "(" * 35 + "1" + ")" * 35  # deeper than max_depth (30)
DEPTH_CASES = [
    "integrate x*y from x = 0 to 1, y = 0 to " + _DEEP,  # plain list, last upper
    "integrate " + _DEEP + "*x from x = 0 to 1, y = 0 to 2",  # plain list, integrand
    "integrate x from x = " + _DEEP + " to 1, y to 2 wrt x, y",  # malformed pair + wrt list
    "integrate x*y dx dy from 0 to " + _DEEP,  # single pair + differentials
    "integrate x*y wrt x, y from " + _DEEP + " to 1",  # leading wrt
    "double integrate x*y from x = 0 to " + _DEEP + ", y = 0 to 2",  # command word
    "iint x*y dx dy from 0 to " + _DEEP,  # command word, one pair
    "multiple integrate " + _DEEP + " from x = 0 to 1, y = 0 to 2",
]


@pytest.mark.parametrize("text", DEPTH_CASES)
def test_nesting_limit_on_every_route(text: str) -> None:
    with pytest.raises(LimitExceededError) as info:
        parse_safe_command(text)
    assert info.value.limit_name == "max_depth"


# Every part is checked, even after a malformed one, so no part escapes the limits.
@pytest.mark.parametrize("text, limit", [
    ("integrate x from 0 to 1, y to 2^101 wrt x, y", "max_exponent"),  # bare 'y' first, then 2^101
    ("integrate x from 0 to 1, y+ to 2, z = 0 to 2^101", "max_exponent"),
    ("double integrate x+ from x = 0 to 2^101, y = 0 to 1", "max_exponent"),
    ("double integrate x from 0 to 1, y to 2 wrt x, 9" + "9" * 60, "max_number_digits"),
    ("integrate x from sin = 0 to 1, y = 0 to (2^100)^100", "max_result_digits"),
])
def test_limits_checked_after_malformed_parts(text: str, limit: str) -> None:
    with pytest.raises(LimitExceededError) as info:
        parse_safe_command(text)
    assert info.value.limit_name == limit


def _pairs(count: int) -> str:
    return ", ".join(f"{name} = 0 to 1" for name in "abcfghkmn"[:count])


ORDER_CASES = {
    # (text, limits or None, expected)
    "6 pairs (default)": (f"integrate x {'from ' + _pairs(6)}", None, "OK"),
    "7 pairs (default)": (f"integrate x {'from ' + _pairs(7)}", None, "LIMIT:max_integral_order"),
    "2 pairs, max 2": (f"integrate x {'from ' + _pairs(2)}", ParserLimits(max_integral_order=2), "OK"),
    "3 pairs, max 2": (f"integrate x {'from ' + _pairs(3)}", ParserLimits(max_integral_order=2), "LIMIT:max_integral_order"),
    "8 pairs, max 8": (f"integrate x {'from ' + _pairs(8)}", ParserLimits(max_integral_order=8), "OK"),
    "9 pairs, max 8": (f"integrate x {'from ' + _pairs(9)}", ParserLimits(max_integral_order=8), "LIMIT:max_integral_order"),
    "command multiple, 7 pairs": (f"multiple integrate x {'from ' + _pairs(7)}", None, "LIMIT:max_integral_order"),
    "command double, 3 pairs, max 2": (f"double integrate x {'from ' + _pairs(3)}", ParserLimits(max_integral_order=2), "LIMIT:max_integral_order"),
    "command triple, max 2": ("triple integrate x from 0 to 1", ParserLimits(max_integral_order=2), "LIMIT:max_integral_order"),
    "7 trailing differentials": ("integrate x from 0 to 1, 0 to 2 dx dy dz dw du dv dt", None, "LIMIT:max_integral_order"),
    "6 trailing differentials": ("integrate x from 0 to 1, 0 to 2 dx dy dz dw du dv", None, "PE:2 bound pairs but 6 integration variables"),
    "7 head differentials": ("integrate x dx dy dz dw du dv dt from 0 to 1, 0 to 2", None, "LIMIT:max_integral_order"),
    "7 trailing wrt names": ("integrate x from 0 to 1, 0 to 2 wrt a, b, c, f, g, h, k", None, "LIMIT:max_integral_order"),
    "7 leading wrt names": ("integrate x wrt a, b, c, f, g, h, k from 0 to 1", None, "LIMIT:max_integral_order"),
    "single pair + 7 differentials": ("integrate x dx dy dz dw du dv dt from 0 to 1", None, "LIMIT:max_integral_order"),
    "3 differentials, max 2": ("integrate x from 0 to 1, 0 to 2 dx dy dz", ParserLimits(max_integral_order=2), "LIMIT:max_integral_order"),
    "dx dy and wrt x, y, max 2": ("integrate x dx dy from 0 to 1, 0 to 2 wrt x, y", ParserLimits(max_integral_order=2), "PE:Give the variables once"),
    # checked before any part is parsed: an oversized or malformed part does not hide the order error
    "7 pairs with 9^9^9": ("integrate x from " + _pairs(6) + ", n = 0 to 9^9^9", None, "LIMIT:max_integral_order"),
    "7 pairs with malformed part": ("integrate x from " + _pairs(6) + ", n = 0 to y+", None, "LIMIT:max_integral_order"),
    "7 pairs with deep part": ("integrate x from " + _pairs(6) + ", n = 0 to " + _DEEP, None, "LIMIT:max_integral_order"),
}


@pytest.mark.parametrize("case", list(ORDER_CASES))
def test_order_limit_on_bounds_and_explicit_variables(case: str) -> None:
    text, limits, expected = ORDER_CASES[case]
    try:
        parse_safe_command(text, limits) if limits is not None else parse_safe_command(text)
        outcome = "OK"
    except LimitExceededError as exc:
        outcome = "LIMIT:" + exc.limit_name
    except MathSyntaxError as exc:
        outcome = "PE:" + str(exc)
    matches = outcome.startswith(expected) if expected.startswith("PE:") else outcome == expected
    assert matches, (text, outcome)


_STATIC = _I + "from x = 0 to {}, y = 0 to 2"
STATIC_CASES = {
    # below / at / above the default limits (exponent 100, result 1000 digits); BUILD: every static
    # check passed and the first expression is about to be built
    "2^99": (_STATIC.format("2^99"), None, "BUILD"),
    "2^100 (at exponent limit)": (_STATIC.format("2^100"), None, "BUILD"),
    "2^101": (_STATIC.format("2^101"), None, "LIMIT:max_exponent"),
    "2^-101": (_STATIC.format("2^-101"), None, "LIMIT:max_exponent"),
    "x^101 (symbolic base)": (_STATIC.format("x^101"), None, "LIMIT:max_exponent"),
    "2^(2^7)": (_STATIC.format("2^(2^7)"), None, "LIMIT:max_exponent"),
    "10^999": (_STATIC.format("10^999"), None, "LIMIT:max_exponent"),
    "9^9^9": (_STATIC.format("9^9^9"), None, "LIMIT:max_exponent"),
    "(10^99)^10 (990 digits)": (_STATIC.format("(10^99)^10"), None, "BUILD"),
    "(10^99)^11 (1089 digits)": (_STATIC.format("(10^99)^11"), None, "LIMIT:max_result_digits"),
    "(2^100)^100": (_STATIC.format("(2^100)^100"), None, "LIMIT:max_result_digits"),
    "exp(exp(100.0))": (_STATIC.format("exp(exp(100.0))"), None, "LIMIT:max_result_digits"),
    "abs(10^50)!": (_STATIC.format("abs(10^50)!"), None, "LIMIT:max_result_digits"),
    "1e999999999": (_STATIC.format("1e999999999"), None, "LIMIT:max_result_digits"),
    "((1 + 1/7^100)^100)^100": (_STATIC.format("((1 + 1/7^100)^100)^100"), None, "LIMIT:max_result_digits"),
    # custom limits
    "2^10, max exponent 10": (_STATIC.format("2^10"), ParserLimits(max_exponent=10), "BUILD"),
    "2^11, max exponent 10": (_STATIC.format("2^11"), ParserLimits(max_exponent=10), "LIMIT:max_exponent"),
    "10^20, max result 20": (_STATIC.format("10^20"), ParserLimits(max_result_digits=20), "LIMIT:max_result_digits"),
    "10^19, max result 20": (_STATIC.format("10^19"), ParserLimits(max_result_digits=20), "BUILD"),
    # every part and route
    "integrand 2^101": ("integrate 2^101*x from x = 0 to 1, y = 0 to 2", None, "LIMIT:max_exponent"),
    "named lower 2^101": (_I + "from x = 2^101 to 1, y = 0 to 2", None, "LIMIT:max_exponent"),
    "plain lower 2^101": (_I + "from 0 to 1, 2^101 to 2", None, "LIMIT:max_exponent"),
    "command word 2^101": ("double integrate x*y from x = 0 to 2^101, y = 0 to 2", None, "LIMIT:max_exponent"),
    "single pair + dx dy 2^101": ("integrate x*y dx dy from 0 to 2^101", None, "LIMIT:max_exponent"),
    "leading wrt 2^101": ("integrate x*y wrt x, y from 0 to 2^101", None, "LIMIT:max_exponent"),
    # statically undefined values are reported before anything is built
    "1/0": (_STATIC.format("1/0"), None, "UNDEFINED"),
    "0^-1": (_STATIC.format("0^-1"), None, "UNDEFINED"),
    "(-1)!": (_STATIC.format("(-1)!"), None, "UNDEFINED"),
}


@pytest.mark.parametrize("case", list(STATIC_CASES))
def test_static_guards_without_building(case: str, monkeypatch) -> None:
    from mathbridge.parser import builder, commands

    class Build(Exception):
        pass

    def forbidden(*_args, **_kwargs):
        raise Build

    monkeypatch.setattr(commands, "parse_safe_expression", forbidden)
    monkeypatch.setattr(builder, "build", forbidden)
    text, limits, expected = STATIC_CASES[case]
    try:
        parse_safe_command(text, limits) if limits is not None else parse_safe_command(text)
        outcome = "OK"
    except Build:
        outcome = "BUILD"
    except UndefinedExpressionError:
        outcome = "UNDEFINED"
    except LimitExceededError as exc:
        outcome = "LIMIT:" + exc.limit_name
    except MathSyntaxError as exc:
        outcome = "PE:" + str(exc)
    assert outcome == expected, (text, outcome)


# Clause orders that are not bound pairs are rejected on the multiple-integral route before any part
# is parsed (a structural error, as in the single-integral grammar), so nothing can escape the limits.
SHAPE_HINT = "Write the bounds as 'from x = 0 to 1, y = 0 to 2' after the integrand"


@pytest.mark.parametrize("text", [
    "double integrate x from 0 to 1 to 2",
    "double integrate x*y from 0",
    "integrate x*y dx dy to 1",
    "double integrate 9^9^9 from 0 to 1 to 2",  # structure first: nothing is parsed
    "double integrate x from 0 to 1 wrt x from 0 to 2",
    "iint x wrt x from 0 to 1 wrt y",
])
def test_unrecognized_bound_structure_on_multiple_route(text: str) -> None:
    with pytest.raises(MathSyntaxError) as info:
        parse_safe_command(text)
    assert str(info.value) == SHAPE_HINT


# Exact hint wording: the example matches the number of integrals, and a wrong count names the
# matching command, so users of the old parser know what to change.
HINTS = {
    "double integrate x*y":
        "Say the integration variables in order, innermost first, e.g. '... dx dy' or '... wrt x, y'",
    "iint x":
        "Say the integration variables in order, innermost first, e.g. '... dx dy' or '... wrt x, y'",
    "triple integrate x*y*z":
        "Say the integration variables in order, innermost first, e.g. '... dx dy dz' or '... wrt x, y, z'",
    "iiint 1":
        "Say the integration variables in order, innermost first, e.g. '... dx dy dz' or '... wrt x, y, z'",
    "quadruple integrate x*y*z*w":
        "Say the integration variables in order, innermost first, e.g. '... dx dy dz dw' or '... wrt x, y, z, w'",
    "multiple integrate x*y":  # no fixed order: two-variable example
        "Say the integration variables in order, innermost first, e.g. '... dx dy' or '... wrt x, y'",
    "double integrate x*y dx dy dz":
        "A double integral needs exactly 2 variables, got 3; for 3 use 'triple integrate'",
    "triple integrate x*y*z*w wrt x, y, z, w":
        "A triple integral needs exactly 3 variables, got 4; for 4 use 'quadruple integrate'",
    "double integrate x dx dy dz dw du":
        "A double integral needs exactly 2 variables, got 5; for 5 use 'multiple integrate'",
    "iiiint x dx dy dz":
        "A quadruple integral needs exactly 4 variables, got 3; for 3 use 'triple integrate'",
    "triple integrate x*y dx dy":
        "A triple integral needs exactly 3 variables, got 2; for 2 use 'double integrate'",
    "double integrate x dx":
        "A double integral needs exactly 2 variables, got 1; for 1 use 'integrate'",
}


@pytest.mark.parametrize("text", list(HINTS))
def test_hint_wording(text: str) -> None:
    with pytest.raises(MathSyntaxError) as info:
        parse_safe_command(text)
    assert str(info.value) == HINTS[text]


def test_missing_variable_hint_is_ambiguity_error() -> None:
    with pytest.raises(AmbiguousNotationError):
        parse_safe_command("triple integrate x*y*z")


# ---------------------------------------------------------------------------
# Limits: configurable integral order, shared token budget
# ---------------------------------------------------------------------------

def test_default_integral_order_limit() -> None:
    assert DEFAULT_LIMITS.max_integral_order == 6
    six = "multiple integrate 1 " + " ".join(f"d{n}" for n in "abcxyz")
    assert len(parse_safe_command(six).variables) == 6
    with pytest.raises(LimitExceededError) as info:
        parse_safe_command("multiple integrate 1 " + " ".join(f"d{n}" for n in "abcxyzw"))
    assert info.value.limit_name == "max_integral_order"


def test_integral_order_is_configurable() -> None:
    strict = ParserLimits(max_integral_order=2)
    assert parse_safe_command("double integrate x*y dx dy", strict).variables == (x, y)
    for text in ("triple integrate x*y*z dx dy dz", "integrate x*y*z wrt x, y, z", "iiint 1"):
        with pytest.raises(LimitExceededError) as info:
            parse_safe_command(text, strict)
        assert info.value.limit_name == "max_integral_order"
    relaxed = ParserLimits(max_integral_order=8)
    eight = "multiple integrate 1 " + " ".join(f"d{n}" for n in "abcwxyzt")
    assert len(parse_safe_command(eight, relaxed).variables) == 8


@pytest.mark.parametrize("value", [0, -1, 2.5, "6", True, None])
def test_invalid_integral_order_limit(value) -> None:
    with pytest.raises(TypeError):
        ParserLimits(max_integral_order=value)


@pytest.mark.parametrize("text", [
    "multiple integrate 1 " + "dx " * 300,
    "multiple integrate 1 wrt " + "x, " * 300 + "x",
    "multiple integrate 1 wrt " + "x*(" * 100 + "x" + ")" * 100 + ", " * 200 + "y",
])
def test_order_limit_checked_before_parsing(text: str) -> None:
    with pytest.raises(LimitExceededError) as info:
        parse_safe_command(text)
    assert info.value.limit_name == "max_integral_order"


def _sum_of_x(token_count: int) -> str:
    """'x+x+...+x' with exactly token_count tokens (odd)."""
    return "+".join(["x"] * ((token_count + 1) // 2))


def test_shared_token_budget_counts_every_part() -> None:
    limit = DEFAULT_LIMITS.max_tokens  # 300
    # integrand (297 tokens) + 2 variable tokens = 299: one below the limit
    assert parse_safe_command(f"double integrate {_sum_of_x(limit - 3)} dx dy").operation == "multi_integrate"
    # integrand (299 tokens) fits a single expression, but not together with the 2 variables
    with pytest.raises(LimitExceededError) as info:
        parse_safe_command(f"double integrate {_sum_of_x(limit - 1)} dx dy")
    assert info.value.limit_name == "max_tokens"
    with pytest.raises(LimitExceededError) as info:
        parse_safe_command(f"integrate {_sum_of_x(limit - 1)} wrt x, y")
    assert info.value.limit_name == "max_tokens"


def test_shared_token_budget_exact_boundary() -> None:
    limit = DEFAULT_LIMITS.max_tokens  # 300
    # exactly at the limit: integrand (297 tokens) + 3 variable tokens = 300 is accepted
    command = parse_safe_command(f"triple integrate {_sum_of_x(limit - 3)} dx dy dz")
    assert command.variables == (x, y, z)
    # one over: integrand (297 tokens) + 4 variable tokens = 301 is rejected
    with pytest.raises(LimitExceededError) as info:
        parse_safe_command(f"quadruple integrate {_sum_of_x(limit - 3)} dx dy dz dw")
    assert info.value.limit_name == "max_tokens"
    # same boundary with 'wrt': 300 accepted, 301 rejected
    assert parse_safe_command(f"integrate {_sum_of_x(limit - 3)} wrt x, y, z").variables == (x, y, z)
    with pytest.raises(LimitExceededError):
        parse_safe_command(f"integrate {_sum_of_x(limit - 3)} wrt x, y, z, w")


def test_shared_budget_with_small_limit() -> None:
    small = ParserLimits(max_tokens=5)
    assert parse_safe_command("double integrate x+y dx dy", small).variables == (x, y)  # 3 + 2 tokens
    with pytest.raises(LimitExceededError):
        parse_safe_command("triple integrate x+y dx dy dz", small)  # 3 + 3 tokens


# ---------------------------------------------------------------------------
# Security: harmless payloads, no legacy parser, no evaluation
# ---------------------------------------------------------------------------

PAYLOADS = [
    "double integrate __import__('os') dx dy",
    "double integrate x.real dx dy",
    "double integrate x[0] dx dy",
    "double integrate x*y dx dy; print(1)",
    "iint (lambda: 1)() dx dy",
    "double integrate x*y wrt x, __class__",
    "double integrate x*y wrt x, y.real",
    "integrate x*y wrt x, eval",
    "double integrate x*y d_ dy",
    "double integrate Symbol('x') dx dy",
    "double integrate x*y dx dy\nimport os",
    "double integrate x*y dx dy # comment",
    "double integrate x*y dx dy`",
]


@pytest.mark.parametrize("text", PAYLOADS)
def test_payloads_rejected(text: str) -> None:
    with pytest.raises(ValueError):
        parse_safe_command(text)


def test_legacy_parser_not_imported_by_multi_integral_path() -> None:
    code = textwrap.dedent(
        """
        import sys
        sys.path.insert(0, REPO_ROOT)
        from mathbridge.parser.commands import parse_safe_command
        parse_safe_command("triple integrate x*y*z dz dy dx")
        for text in ("double integrate x*y", "iint x dx dy from 0 to 1"):
            try:
                parse_safe_command(text)
            except ValueError:
                pass
        legacy = {"mathbridge.parser.expression_parser", "mathbridge.parser.matrix_parser"}
        print(sorted(legacy & set(sys.modules)))
        """
    ).replace("REPO_ROOT", repr(str(REPO_ROOT)))
    completed = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stderr[-2000:]
    assert completed.stdout.strip() == "[]"


# ---------------------------------------------------------------------------
# Compatibility with the old parser (harmless constant inputs; old parser used as a reference only)
# ---------------------------------------------------------------------------

AGREES_WITH_OLD_PARSER = [
    "double integrate (x*y)dx dy",
    "integrate x*sin(y) dx dy",
    "integrate x*y*sin(z) dx dy dz",
    "triple integrate x*y*z dz dy dx",
    "double integrate x + y wrt x, y",
    "integrate x^2*sin(3*y) dx dy",
]


@pytest.mark.parametrize("text", AGREES_WITH_OLD_PARSER)
def test_agrees_with_old_parser(text: str) -> None:
    from mathbridge.parser.expression_parser import parse_math_input

    old = parse_math_input(text)
    new = parse_safe_command(text)
    assert old.operation in {"double_integrate", "multi_integrate"}
    assert old.multi_limits is None and old.double_limits is None
    assert simplify(old.lhs - new.expression) == 0
    assert tuple(old.wrt_vars) == new.variables  # same inner-to-outer order


# Intentional differences (approved): the old parser guessed or changed these.
INTENTIONAL_DIFFERENCES = [
    "double integrate x*y",  # old: variables picked by the solver
    "triple integrate x*y*z",  # old: variables picked by the solver
    "double integrate x*y dx dy dz",  # old: silently became a triple integral
]


@pytest.mark.parametrize("text", INTENTIONAL_DIFFERENCES)
def test_intentional_differences_from_old_parser(text: str) -> None:
    from mathbridge.parser.expression_parser import parse_math_input

    parse_math_input(text)  # accepted by the old parser
    with pytest.raises(MathSyntaxError):
        parse_safe_command(text)


# ---------------------------------------------------------------------------
# Resource limits and fuzzing: isolated subprocess with timeout and CPU rlimit
# ---------------------------------------------------------------------------

_RUNNER = textwrap.dedent(
    """
    import json, resource, sys, time
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_SECONDS, CPU_SECONDS))
    sys.path.insert(0, REPO_ROOT)
    from mathbridge.parser.commands import SafeCommand, parse_safe_command
    results = []
    for text in json.loads(sys.stdin.read()):
        start = time.perf_counter()
        try:
            outcome = "ok" if isinstance(parse_safe_command(text), SafeCommand) else "BAD RESULT"
        except ValueError as exc:
            outcome = type(exc).__name__
        except Exception as exc:
            outcome = "UNEXPECTED " + type(exc).__name__ + ": " + str(exc)[:200]
        results.append([text, outcome, time.perf_counter() - start])
    print(json.dumps(results))
    """
)


def _run_isolated(texts: list[str], timeout: float = 60.0) -> list[list]:
    code = _RUNNER.replace("CPU_SECONDS", str(int(timeout))).replace("REPO_ROOT", repr(str(REPO_ROOT)))
    try:
        completed = subprocess.run(
            [sys.executable, "-I", "-c", code],
            input=json.dumps(texts), capture_output=True, text=True, timeout=timeout, check=False,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"Command parser did not finish within {timeout}s")
    assert completed.returncode == 0, completed.stderr[-2000:]
    return json.loads(completed.stdout)


EXPENSIVE = [
    "double integrate 9^9^9 dx dy",
    "double integrate x dx dy wrt x, 9^9^9",
    "iiint x^1000000 dx dy dz",
    "triple integrate exp(exp(100.0)) dx dy dz",
    "double integrate (((x^100)^100)^100) dx dy",
    "double integrate 1e999999999*x dx dy",
    "multiple integrate " + "(" * 40 + "x" + ")" * 40 + " dx dy dz dw du dv",
    "multiple integrate " + "x " * 120 + "dx dy",
    "multiple integrate 1 " + "dx " * 330,
    "multiple integrate 1 wrt " + ",".join(["x"] * 480),
    "integrate x" + " dx" * 330,
]


def test_expensive_inputs_are_rejected_quickly() -> None:
    for text, outcome, seconds in _run_isolated(EXPENSIVE):
        assert not outcome.startswith(("UNEXPECTED", "BAD")), (text[:80], outcome)
        assert outcome != "ok", text[:80]
        assert seconds < 2.0, (text[:80], seconds)


def test_fuzz_never_crashes() -> None:
    rng = random.Random(4021)
    words = ["double integrate", "triple integral of", "iint", "iiint", "multiple integrate", "integrate", "int"]
    integrands = ["x*y", "x + y*z", "sin(x)*y", "(x*y)", "1", "x^2", "e^x", "x*", "(x", "x)", "", "2^3^4"]
    tails = ["dx", "dy", "dz", "dw", "dt", "de", "d", "wrt", "x,", "y", ",", "from", "0", "to", "1", "=", "dx*dy"]
    texts = []
    for _ in range(3000):
        tail = " ".join(rng.choice(tails) for _ in range(rng.randint(0, 7)))
        texts.append(f"{rng.choice(words)} {rng.choice(integrands)} {tail}".strip())
    results = _run_isolated(texts, timeout=120.0)
    assert len(results) == len(texts)
    for text, outcome, seconds in results:
        assert not outcome.startswith(("UNEXPECTED", "BAD")), (text, outcome)
        assert seconds < 2.0, (text, seconds)
    assert any(outcome == "ok" for _, outcome, _ in results)
