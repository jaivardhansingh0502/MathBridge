"""Tests for multiple integrals in the safe LaTeX wrapper, Task 02B-2 step 4B-3.

Expected values are worked out by hand (or known by construction in the fuzz tests), not produced by
the code under test. LaTeX writes the outermost integral first and the innermost differential first;
`variables` and `multi_bounds` are both innermost first.
"""

from __future__ import annotations

import json
import random
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import sympy
from sympy import Abs, Integer, Rational, Symbol, cos, exp, integrate, log, oo, pi, sin, sqrt, symbols
from sympy.parsing import sympy_parser

from mathbridge.parser import latex as latex_module
from mathbridge.parser.latex import MAX_LATEX_LENGTH, parse_safe_latex
from mathbridge.parser.limits import LimitExceededError, ParserLimits, UndefinedExpressionError
from mathbridge.parser.tokenizer import AmbiguousNotationError, MathSyntaxError

REPO_ROOT = Path(__file__).resolve().parents[1]
x, y, z, u, v, w, a, b, d = symbols("x y z u v w a b d")


def _parse(latex: str, limits: ParserLimits | None = None):
    result = parse_safe_latex(latex, limits) if limits else parse_safe_latex(latex)
    assert result.kind == "command" and result.value.operation == "multi_integrate"
    assert result.value.bounds is None
    return result.value


# ---------------------------------------------------------------------------
# Exact meaning
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "latex, expression, variables",
    [
        (r"\iint x y \, dx \, dy", x * y, (x, y)),
        (r"\iint x y \, dy \, dx", x * y, (y, x)),
        (r"\int \int x \, dy \, dx", x, (y, x)),
        (r"\iiint x \, dz \, dx \, dy", x, (z, x, y)),
        (r"\int \iint x \, dx \, dy \, dz", x, (x, y, z)),
        (r"\iiiint x \, dw \, dx \, dy \, dz", x, (w, x, y, z)),
        (r"\iiint \iint x \, dx \, dy \, dz \, du \, dv", x, (x, y, z, u, v)),
        (r"\iiint \iiint x \, dw \, dv \, du \, dz \, dy \, dx", x, (w, v, u, z, y, x)),
        (r"\iint 5 \, dx \, dy", 5, (x, y)),
        (r"\iint a b \, dx \, dy", a * b, (x, y)),
        (r"\iint \frac{x}{y} \, dx \, dy", x / y, (x, y)),
        (r"\iint \lvert x \rvert \, dx \, dy", Abs(x), (x, y)),
    ],
)
def test_indefinite(latex: str, expression, variables) -> None:
    command = _parse(latex)
    assert (command.expression, command.variables, command.multi_bounds) == (expression, variables, ())


# The value of each integral, worked out by hand. The integrand and bounds are chosen so that pairing a
# bound with the wrong differential gives another value (or no number at all).
_VALUES = [
    # inner x: 0..2 -> 2; outer y: 0..1 -> 2 (swapped pairing: 1/2 * 2 = 1)
    (r"\int_{0}^{1}\int_{0}^{2} x \, dx \, dy", (x, y), ((0, 2), (0, 1)), 2),
    # inner y: 0..2, outer x: 0..1 -> 1/2 * 2 = 1
    (r"\int_{0}^{1}\int_{0}^{2} x \, dy \, dx", (y, x), ((0, 2), (0, 1)), 1),
    # inner x: y^3/2; outer: 1/8
    (r"\int_{0}^{1}\int_{0}^{y} x y \, dx \, dy", (x, y), ((0, y), (0, 1)), Rational(1, 8)),
    # inner y: x^3/2; outer x to 2: 16/8 = 2
    (r"\int_{0}^{2}\int_{0}^{x} x y \, dy \, dx", (y, x), ((0, x), (0, 2)), 2),
    # inner x from y to 1: (1 - y^2)/2; outer: 1/2 - 1/6 = 1/3
    (r"\int_{0}^{1}\int_{y}^{1} x \, dx \, dy", (x, y), ((y, 1), (0, 1)), Rational(1, 3)),
    # inner y from x^2 to x: x - x^2; outer: 1/2 - 1/3 = 1/6
    (r"\int_{0}^{1}\int_{x^{2}}^{x} 1 \, dy \, dx", (y, x), ((x**2, x), (0, 1)), Rational(1, 6)),
    # Dirichlet integral over the simplex: 1/6! = 1/720
    (r"\int_{0}^{1}\int_{0}^{1-x}\int_{0}^{1-x-y} x y z \, dz \, dy \, dx",
     (z, y, x), ((0, 1 - x - y), (0, 1 - x), (0, 1)), Rational(1, 720)),
    # x: 0..1, y: 0..2, z: 0..3, integrand x y^2 -> 1/2 * 8/3 * 3 = 4
    (r"\int_{0}^{3}\int_{0}^{2}\int_{0}^{1} x y^{2} \, dx \, dy \, dz", (x, y, z), ((0, 1), (0, 2), (0, 3)), 4),
    # order 4: w: 0..1 -> 1/2, z: 0..2 -> 2, y: 0..3 -> 3, x: 0..4 -> 4, integrand w -> 12
    (r"\int_{0}^{4}\int_{0}^{3}\int_{0}^{2}\int_{0}^{1} w \, dw \, dz \, dy \, dx",
     (w, z, y, x), ((0, 1), (0, 2), (0, 3), (0, 4)), 12),
    # order 5: 1/2 * 2 * 3 * 4 * 5 = 60
    (r"\int_{0}^{5}\int_{0}^{4}\int_{0}^{3}\int_{0}^{2}\int_{0}^{1} v \, dv \, dw \, dz \, dy \, dx",
     (v, w, z, y, x), ((0, 1), (0, 2), (0, 3), (0, 4), (0, 5)), 60),
    # order 6: 1/2 * 6!/1 = 360
    (r"\int_{0}^{6}\int_{0}^{5}\int_{0}^{4}\int_{0}^{3}\int_{0}^{2}\int_{0}^{1} u \, du \, dv \, dw \, dz \, dy \, dx",
     (u, v, w, z, y, x), ((0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6)), 360),
    # order 6, a chain of dependent bounds: volume of the ordered simplex = 1/6!
    (r"\int_{0}^{1}\int_{0}^{x}\int_{0}^{y}\int_{0}^{z}\int_{0}^{u}\int_{0}^{v} 1 \, dw \, dv \, du \, dz \, dy \, dx",
     (w, v, u, z, y, x), ((0, v), (0, u), (0, z), (0, y), (0, x), (0, 1)), Rational(1, 720)),
]


@pytest.mark.parametrize("latex, variables, bounds, value", _VALUES)
def test_definite_pairing_and_value(latex: str, variables, bounds, value) -> None:
    command = _parse(latex)
    assert command.variables == variables and command.multi_bounds == bounds
    result = command.expression  # integrated here, in the test only, innermost first
    for variable, (lower, upper) in zip(command.variables, command.multi_bounds):
        result = integrate(result, (variable, lower, upper))
    assert result == value


@pytest.mark.parametrize(
    "outer, inner, integrand, expected_outer, expected_inner, expression",
    [
        ("_{a}^{b}", r"_{-\pi}^{\pi}", r"\sin(x) \cos(y)", (a, b), (-pi, pi), sin(x) * cos(y)),
        (r"_{0}^{\infty}", r"_{0}^{\infty}", "e^{-x-y}", (0, oo), (0, oo), exp(-x - y)),
        ("_{0}^{1}", r"_{-\sqrt{1-y^2}}^{\sqrt{1-y^2}}", "1", (0, 1), (-sqrt(1 - y**2), sqrt(1 - y**2)), 1),
        (r"_{\frac{1}{2}}^{2}", "_{2y}^{(y+1)^{2}}", "x", (Rational(1, 2), 2), (2 * y, (y + 1) ** 2), x),
        ("_0^1", "_0^2", "x", (0, 1), (0, 2), x),
        ("^1_0", "^{2}_{0}", "x", (0, 1), (0, 2), x),
        ("_{0}^{1}", r"_{0}^{\pi}", "x", (0, 1), (0, pi), x),
        ("_{1}^{0}", "_{2}^{0}", "x", (1, 0), (2, 0), x),  # reversed bounds are kept
    ],
)
def test_bounds_are_kept_exactly(outer, inner, integrand, expected_outer, expected_inner, expression) -> None:
    command = _parse(rf"\int{outer} \int{inner} {integrand} \, dx \, dy")
    assert command.variables == (x, y) and command.multi_bounds == (expected_inner, expected_outer)
    assert command.expression == expression


@pytest.mark.parametrize(
    "latex",
    [
        r"\int_{0}^{1}\int_{0}^{y} x y dx dy", r"\int_0^1\int_0^y x y\,dx\,dy", r"\int_0^1 \! \int_0^y x y \; dx \: dy",
        r"\int_{0}^{1}\,\int_{0}^{y}\,x\,y\,dx\,dy", r"\int_{0}^{1}\quad\int_{0}^{y} x y \qquad dx \quad dy",
        r"\int_{0}^{1}\int_{0}^{y} x y \, \mathrm{d}x \, \mathrm{d}y", r"\int_{0}^{1}\int_{0}^{y} x y\mathrm{d}x\mathrm{d}y",
        r"\int_{0}^{1}\displaystyle\int_{0}^{y} x y \, d x \, d y", r"\int_{0}^{1}\int_{0}^{y} {x y} dx dy",
        r"\int_{0}^{1}\int_{0}^{y} \left(x y\right) dx dy", r"\int_{0}^{1}\int_{0}^{y} (x y)dx dy",
        "$$\\int_{0}^{1}\n\\int_{0}^{y}\n x y\t dx \r\n dy$$", r"\[\int_{0}^{1}\int_{0}^{y} x \cdot y \, dx \, dy\]",
        r"$\int _{0} ^{1} \int _{ 0 } ^{ y } x \times y \, dx \, dy$", r"\(\int^{1}_{0}\int^{y}_{0} x y \, dx \, dy\)",
    ],
)
def test_spacing_and_grouping(latex: str) -> None:
    command = _parse(latex)
    assert (command.expression, command.variables, command.multi_bounds) == (x * y, (x, y), ((0, y), (0, 1)))


def test_d_as_an_ordinary_variable() -> None:
    assert _parse(r"\iint y d \cdot x \, dx \, dy").expression == d * x * y
    assert _parse(r"\iint x^{d} y \, dx \, dy").expression == x**d * y
    assert _parse(r"\iint x_d y \, dx \, dy").expression == Symbol("x_d") * y


@pytest.mark.parametrize(
    "integrand, expression",
    [
        ("d e^{x}", d * exp(x)), ("de^{-x^2-y^2}", d * exp(-(x**2) - y**2)), (r"x d \cdot \pi", pi * d * x),
        (r"x d \pi", pi * d * x), ("a d - b y", a * d - b * y), ("a b d", a * b * d), ("(a d)x", a * d * x),
        ("d(x+y)", d * (x + y)), ("d^2 x", d**2 * x), ("d_1 x", Symbol("d_1") * x), ("d+x", d + x),
        (r"d\frac{x}{y}", d * x / y), (r"\frac{x}{d}y", x * y / d), ("x y d", d * x * y), ("D x", Symbol("D") * x),
        (r"\delta x", Symbol("delta") * x), (r"x \cdot y", x * y), (r"x \div y", x / y),
        (r"d \cdot \sin(x)", d * sin(x)), (r"d \cdot \theta", d * Symbol("theta")),
    ],
)
@pytest.mark.parametrize("signs, bounds", [(r"\iint", ()), (r"\int_{0}^{1}\int_{0}^{2}", ((0, 2), (0, 1)))])
def test_valid_uses_of_the_letter_d_are_accepted(signs, bounds, integrand, expression) -> None:
    command = _parse(rf"{signs} {integrand} \, dx \, dy")
    assert (command.expression, command.variables, command.multi_bounds) == (expression, (x, y), bounds)


@pytest.mark.parametrize("integrand", [
    r"y \mathrm{d}e^{x}", r"y \mathrm{d}\pi", r"y {\mathrm{d}}{\pi}", r"y \mathrm{d}\mathrm{e}^{x}", "x de y", "x dI y",
    r"x \, de", r"x \, d\theta y",
])
def test_differentials_of_constants_are_not_read_as_products(integrand: str) -> None:
    with pytest.raises(MathSyntaxError):
        parse_safe_latex(rf"\iint {integrand} \, dx \, dy")


# ---------------------------------------------------------------------------
# Rejections
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "latex, message",
    [
        # differentials: missing, extra, duplicate, misplaced, glued
        (r"\iint x", "exactly 2 differentials"),
        (r"\iint x \, dx", "got 1"),
        (r"\iint x \, dx \, dy \, dz", "got 3"),
        (r"\int_{0}^{1}\int_{0}^{1} x \, dx", "got 1"),
        (r"\int_{0}^{1}\int_{0}^{1} x \, dx \, dy \, dz", "got 3"),  # the translator drops both bounds
        (r"\int_{0}^{1}\int_{0}^{1} x \, dx \, dx", "only once"),
        (r"\iint x \, dx \, dx", "only once"),
        (r"\iint x \, dx \, dy + 1", "got 0"),
        (r"\iint x \, dxdy", "got 0"),
        (r"\iint 2dx \, dy", "got 1"),
        (r"\iint dx \, dy \, x", "got 0"),
        (r"\iint dx \, x \, dy", "got 1"),
        (r"\iint \frac{dx \, dy}{x + y}", "got 0"),
        (r"\iint x \, {dx \, dy}", "got 0"),
        (r"\iint dz \, x \, dx \, dy", "looks like a differential"),
        (r"\iint x \frac{dz}{z} \, dx \, dy", "looks like a differential"),
        (r"\iint \, dx \, dy", "integrand is missing"),
        (r"\int_{0}^{1}\int_{0}^{1} dx \, dy", "integrand is missing"),
        # polar and other Greek differentials: deferred
        (r"\int_{0}^{2\pi}\int_{0}^{1} r \, dr \, d\theta", r"d\\theta are not supported"),
        (r"\iint r \, d\theta \, dr", r"d\\theta are not supported"),
        (r"\iint r \, dr \, \mathrm{d}\phi", r"d\\theta are not supported"),
        # bounds: missing, partial, mixed, on \iint
        (r"\iint_{D} x \, dx \, dy", "regions"),
        (r"\iint_{0}^{1} x \, dx \, dy", "regions"),
        (r"\int_{0}^{1}\iint_{0}^{1} x \, dx \, dy \, dz", "regions"),
        (r"\int_{0}\int_{0}^{1} x \, dx \, dy", "both bounds"),
        (r"\int_{0}^{1}\int^{1} x \, dx \, dy", "both bounds"),
        (r"\int_{0}_{1}\int_{0}^{1} x \, dx \, dy", "both bounds"),
        (r"\int_{0}^{1}^{2}\int_{0}^{1} x \, dx \, dy", "both bounds"),
        (r"\int_{0}^{1}\int x \, dx \, dy", "every integral"),
        (r"\int\int_{0}^{1} x \, dx \, dy", "every integral"),
        (r"\int_{0}^{1}\iint x \, dx \, dy \, dz", "every integral"),
        (r"\int_{}^{1}\int_{0}^{1} x \, dx \, dy", "lower bound is missing"),
        (r"\int_{0}^{\,}\int_{0}^{1} x \, dx \, dy", "upper bound is missing"),
        (r"\int_\pi^{4}\int_{0}^{1} x \, dx \, dy", "braces"),
        # structure: integral signs must come first and together
        (r"\int x \, dx \int y \, dy", "must start with"),
        (r"\int_{0}^{1} dx \int_{0}^{x} y \, dy", "must start with"),
        (r"\int_{0}^{1}\left(\int_{0}^{x} y \, dy\right) dx", "must start with"),
        (r"\int_{0}^{1}{\int_{0}^{x} y \, dy} dx", "must start with"),
        (r"2\iint x \, dx \, dy", "must start with"),
        (r"\int_{0}^{\int x dx}\int_{0}^{1} x \, dx \, dy", "must start with"),
        (r"\iint \lim_{x \to 0} x \, dx \, dy", "lim"),
        (r"\iint \begin{pmatrix} x \end{pmatrix} \, dx \, dy", "begin"),
        (r"\iint \frac{\partial}{\partial x} x \, dx \, dy", "partial"),
        (r"\iint x \, dx \, dy = 2", "got 0"),
        # order: the written order is never changed
        (r"\int_{0}^{x}\int_{0}^{1} x \, dx \, dy", "integrated first"),
        (r"\int_{0}^{y}\int_{0}^{1} x \, dx \, dy", "must not contain y"),
        (r"\int_{0}^{1}\int_{0}^{x} x \, dx \, dy", "must not contain x"),
        (r"\int_{0}^{x}\int_{0}^{y} x \, dx \, dy", "circle"),
        (r"\int_{0}^{1}\int_{0}^{z}\int_{0}^{1} x \, dz \, dy \, dx", "integrated first"),
        # variables that are constants
        (r"\iint x \, de \, dx", "variable"),
        (r"\int_{0}^{1}\int_{0}^{1} x \, dI \, dx", "variable"),
        # unsupported commands
        (r"\oint \int x \, dx \, dy", "Unsupported"),
        (r"\int\limits_{0}^{1}\int x \, dx \, dy", "Unsupported"),
        (r"\iiiiint x \, dx", "Unsupported"),
        (r"\iintx \, dx \, dy", "Unsupported"),
    ],
)
def test_rejections(latex: str, message: str) -> None:
    with pytest.raises(MathSyntaxError, match=message):
        parse_safe_latex(latex)


@pytest.mark.parametrize(
    "hidden", ["y d{x}", "y{d}x", "y {d}{x}", "{y d}x", r"\mathrm{d}{x}", r"d\mathrm{x}", "ydx", "y d x z", r"y d\,x z",
               r"\sqrt{y dx}", "y^{dx}", r"y{{d}}{{x}}", r"\frac{1}{y}{d}x", "y^{2}{d}x"],
)
@pytest.mark.parametrize("signs", [r"\iint", r"\int_{0}^{1}\int_{0}^{2}"])
def test_hidden_differentials_are_rejected(signs: str, hidden: str) -> None:
    with pytest.raises(AmbiguousNotationError, match="looks like a differential"):
        parse_safe_latex(rf"{signs} {hidden} z \, dx \, dy")


@pytest.mark.parametrize("part", ["y dx", "y{d}x", "1, z = 0 to 1", "1, 2", "z = 1", "1 to 2", "1 wrt x", "1 and 2", "TO"])
@pytest.mark.parametrize("template", [
    r"\int_{0}^{PART}\int_{0}^{1} x \, dx \, dy", r"\int_{0}^{1}\int_{PART}^{1} x \, dx \, dy",
    r"\int_{0}^{1}\int_{0}^{1} PART \, dx \, dy", r"\iint PART \, dx \, dy",
])
def test_parts_cannot_inject_clauses_or_differentials(template: str, part: str) -> None:
    with pytest.raises(MathSyntaxError):
        parse_safe_latex(template.replace("PART", part))


@pytest.mark.parametrize("word", ["to", "from", "wrt", "and"])
def test_clause_words_built_from_mathrm_are_rejected(word: str) -> None:
    letters = "".join(rf"\mathrm{{{letter}}}" for letter in word)
    with pytest.raises(ValueError):
        parse_safe_latex(rf"\iint x {letters} 5 \, dx \, dy")


# ---------------------------------------------------------------------------
# Independent review findings: root indices, exponent binding, upright d
# ---------------------------------------------------------------------------

_BOTH = pytest.mark.parametrize("signs", [r"\iint", r"\int_{0}^{1}\int_{0}^{2}"])


@_BOTH
@pytest.mark.parametrize(
    "integrand, expression",
    [
        (r"\sqrt[3]{d} x", d ** Rational(1, 3) * x), (r"\sqrt [ 3 ] {d} x", d ** Rational(1, 3) * x),
        (r"\sqrt[d]{y} x", y ** (1 / d) * x), (r"\sqrt{d} x", sqrt(d) * x), (r"\frac{\sqrt[3]{d}}{2} x", d ** Rational(1, 3) * x / 2),
        (r"\sqrt[3]{d}\sqrt[3]{x}", d ** Rational(1, 3) * x ** Rational(1, 3)),
    ],
)
def test_radicand_d_is_not_a_differential(signs: str, integrand: str, expression) -> None:
    assert _parse(rf"{signs} {integrand} \, dx \, dy").expression == expression


@_BOTH
@pytest.mark.parametrize("integrand", [
    r"\sqrt[3]{y}{d}x", r"\sqrt[3]{y{d}x}", r"\sqrt[{d}x]{y}", r"\sqrt[3]{y}d{x}", r"(y]{d}x", r"[y]{d}x", r"\sqrt[[3]]{d}x",
    r"\sqrt[3]{\sqrt[3]{y}{d}x}",
])
def test_root_index_does_not_hide_differentials(signs: str, integrand: str) -> None:
    with pytest.raises(MathSyntaxError):
        parse_safe_latex(rf"{signs} {integrand} z \, dx \, dy")


@_BOTH
@pytest.mark.parametrize(
    "integrand, expression",
    [
        (r"\log_{10}(x^{2})", log(x**2, 10)), (r"\log_{10}(x)^{2}", log(x, 10) ** 2), (r"(\log_{10} x)^{2}", log(x, 10) ** 2),
        (r"\log_{10}\left(x^2\right)", log(x**2, 10)), (r"\log_{10}{x^2}", log(x**2, 10)), (r"\log_{10} x", log(x, 10)),
        (r"\log_2 8", 3), (r"\log_{10} x + y^2", log(x, 10) + y**2), (r"|\log_{10} x|", Abs(log(x, 10))),
        (r"\lvert \log_{10} x \rvert", Abs(log(x, 10))), (r"\left(\log_{10} x\right) y", log(x, 10) * y),
        (r"\log_{10}\frac{x}{y}", log(x / y, 10)), (r"\frac{\log_{10} x}{2}", log(x, 10) / 2), (r"\log_{10}(x) y", log(x, 10) * y),
        (r"\log_{10}(\sqrt[3]{x})", log(x ** Rational(1, 3), 10)), (r"\ln x^2", log(x**2)), (r"\sin x^2", sin(x**2)),
        (r"\sin^{2}(x)", sin(x) ** 2), (r"\sin(x)^2", sin(x) ** 2), (r"\sin{x^2}", sin(x**2)), (r"(\sqrt[3]{x})^2", x ** Rational(2, 3)),
        (r"\sqrt{x}^{2}", x), (r"\frac{x}{2}^{2}", x**2 / 4), (r"\sin(\sqrt[3]{x})", sin(x ** Rational(1, 3))),
    ],
)
def test_clear_exponents_and_arguments(signs: str, integrand: str, expression) -> None:
    assert _parse(rf"{signs} {integrand} \, dx \, dy").expression == expression


_AMBIGUOUS_EXPONENTS = [
    r"\log_{10} x^{2}", r"\log_{10} x^2", r"\log_2 x^2", r"\log _{10} \, x \, ^2", r"\log_{10} 2x^2", r"\log_{10} 10^2",
    r"\log_{10}{x}^2", r"\log_{10} {x} ^2", r"\log_{10}{{x}}^2", r"{\log_{10} x}^2", r"{{\log_{10} x}}^2", r"\log_{10} x!",
    r"\log_{10}\frac{x}{y}^2", r"\log_{10}\sqrt[3]{x}", r"\log_{10} x y^2", r"\log_{10} x \cdot y^2", r"\log_{10} x / y",
    r"\log_{10}^{2} x", r"\log_{10} |x|^2", r"|y| \log_{10} x |y|^2", r"\sqrt{\log_{10} x^2}", r"\log_{10}(\log_{2} x^2)",
    r"\frac{1}{\log_{10} x^2}", r"\log_{\log_{2} y^2}(x)", r"e^{\log_{10} x^2}", r"\log_{10} \log_{2} x^2",
    r"\sin{x}^2", r"\ln{x}^{2}", r"\exp{x}^2", r"\sin^{2}{x}^3", r"\sin\frac{x}{2}^2", r"\sin{x}!",
    r"\ln\sqrt[3]{x}", r"\sin \sqrt[3]{x}", r"\sin^{2}\sqrt[3]{x}", r"\sqrt[3]{x}^2", r"\sqrt[3]{x} \, ^{2}", r"\sqrt[3]{x}!",
]


@_BOTH
@pytest.mark.parametrize("integrand", _AMBIGUOUS_EXPONENTS)
def test_ambiguous_exponents_are_rejected(signs: str, integrand: str) -> None:
    with pytest.raises(MathSyntaxError, match="ambiguous|log_"):
        parse_safe_latex(rf"{signs} {integrand} \, dx \, dy")


@pytest.mark.parametrize("part", [r"\log_{10} z^2", r"\sqrt[3]{z}^2", r"\ln{z}^2"])
@pytest.mark.parametrize("bounds", ["_{PART}^{1}", "_{0}^{PART}"])
def test_ambiguous_exponents_are_rejected_in_bounds(bounds: str, part: str) -> None:
    with pytest.raises(AmbiguousNotationError):
        parse_safe_latex(rf"\int{bounds.replace('PART', part)}\int_{{0}}^{{1}} x \, dx \, dy")


@pytest.mark.parametrize("latex", [
    r"\iint x y \, \mathrm{d}x \, \mathrm{d}y", r"\iint x y\mathrm{d}x\mathrm{d}y", r"\iint x y \mathrm {d} x \mathrm{ d } y",
    r"\iint x y \, dx \, \mathrm{d}y", r"\iint x y \, \mathrm{d}x \, dy",
])
def test_upright_trailing_differentials_are_accepted(latex: str) -> None:
    command = _parse(latex)
    assert (command.expression, command.variables) == (x * y, (x, y))


@_BOTH
@pytest.mark.parametrize("upright", [r"\mathrm{d}", r"\mathrm {d}", r"\mathrm{ d }", r"{\mathrm{d}}"])
@pytest.mark.parametrize("use", [
    r"y D", r"D \cdot y", "D + y", r"\frac{D}{2}", r"\frac{y}{D}", "y^{D}", "D(y)", "(D)y", "D^{2} y", r"\sqrt[3]{D} y", "D e^{y}", r"D \pi",
])
def test_upright_d_is_only_a_differential(signs: str, use: str, upright: str) -> None:
    with pytest.raises(AmbiguousNotationError, match="looks like a differential"):
        parse_safe_latex(rf"{signs} {use.replace('D', upright)} \, dx \, dy")


@pytest.mark.parametrize("bound", [r"\mathrm{d}", r"2 \cdot \mathrm{d}", r"\mathrm{d}z"])
def test_upright_d_is_rejected_in_bounds(bound: str) -> None:
    with pytest.raises(AmbiguousNotationError, match="looks like a differential"):
        parse_safe_latex(rf"\int_{{0}}^{{{bound}}}\int_{{0}}^{{1}} x \, dx \, dy")


@pytest.mark.parametrize("latex, expression", [(r"\int \sqrt[3]{d} x \, dx", d ** Rational(1, 3) * x)])
def test_single_integral_reading_is_unchanged(latex: str, expression) -> None:
    assert parse_safe_latex(latex).value.expression == expression


def test_single_integral_log_base_binding_is_rejected() -> None:  # step 4B-4: was silently (log_10 x)^2
    with pytest.raises(AmbiguousNotationError, match="log"):
        parse_safe_latex(r"\int \log_{10} x^{2} \, dx")


# ---------------------------------------------------------------------------
# Structure is validated before translation and construction
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("latex", [
    r"\iint 9^{9^{9}}", r"\int_{0}^{1}\int 9^{9^{9}} \, dx \, dy", r"\iint 9^{9^{9}} \, dx \, dx",
    r"\int_{0}^{1}\int_{0}^{1} 9^{9^{9}} \, dx \, dy \, dz", r"\iiiint\iiint x \, dx",
])
def test_bad_structure_is_rejected_before_translation(latex: str, monkeypatch) -> None:
    def _boom(*args, **kwargs):
        raise AssertionError("translated or parsed before the structure was checked")

    monkeypatch.setattr(latex_module, "latex_to_mathbridge", _boom)
    monkeypatch.setattr(latex_module, "parse_safe_command", _boom)
    monkeypatch.setattr(latex_module, "parse_safe_expression", _boom)
    with pytest.raises((MathSyntaxError, LimitExceededError)):
        parse_safe_latex(latex)


def test_bad_order_is_rejected_before_anything_is_built(monkeypatch) -> None:
    from mathbridge.parser import commands

    def _boom(*args, **kwargs):
        raise AssertionError("built before the order was checked")

    monkeypatch.setattr(commands, "parse_safe_expression", _boom)
    with pytest.raises(MathSyntaxError, match="integrated first"):
        parse_safe_latex(r"\int_{0}^{x}\int_{0}^{1} x \, dx \, dy")


def test_no_integration_and_no_legacy_parser(monkeypatch) -> None:
    from mathbridge.parser import expression_parser, matrix_parser

    def _boom(*args, **kwargs):
        raise AssertionError("forbidden call")

    for owner, name in (
        (expression_parser, "parse_math_input"), (matrix_parser, "parse_matrix_command"),
        (matrix_parser, "parse_matrix_expr"), (sympy_parser, "parse_expr"), (sympy, "integrate"),
        (sympy.Integral, "doit"), (sympy.Integral, "__new__"),
    ):
        monkeypatch.setattr(owner, name, _boom)
    _parse(r"\iint x y \, dx \, dy")
    _parse(r"\int_{0}^{1}\int_{0}^{y} x y \, dx \, dy")


# ---------------------------------------------------------------------------
# Tampered translator output
# ---------------------------------------------------------------------------

_DEFINITE = r"\int_{0}^{1}\int_{0}^{y} x \, dx \, dy"  # -> 'double integrate x from y = 0 to 1, x = 0 to y'
_INDEFINITE = r"\iint x \, dx \, dy"


@pytest.mark.parametrize(
    "latex, tampered",
    [
        (_DEFINITE, "double integrate x from x = 0 to 1, y = 0 to 1"),  # bounds exchanged
        (_DEFINITE, "double integrate x from y = 1 to 0, x = 0 to y"),  # bounds reversed
        (_DEFINITE, "double integrate x from y = 0 to 1, x = 0 to 1"),  # dependency lost
        (_DEFINITE, "double integrate x from y = 0 to 1, x = 0 to -y"),  # sign changed
        (_DEFINITE, "double integrate x from y = 0 to 1, x = 0 to y + 1"),
        (_DEFINITE, "double integrate y from y = 0 to 1, x = 0 to y"),  # integrand changed
        (_DEFINITE, "double integrate x"),  # bounds dropped
        (_DEFINITE, "double integrate x from 0 to 1, 0 to y"),  # names dropped: pairs swapped
        (_DEFINITE, "double integrate x from y = 0 to 1, z = 0 to y"),  # variable changed
        (_DEFINITE, "double integrate x from y = 0 to 1, x = 0 to y, z = 0 to 1"),  # bound added
        (_DEFINITE, "triple integrate x from y = 0 to 1, x = 0 to y, z = 0 to 1"),
        (_DEFINITE, "double integrate x dy dx from y = 0 to 1, x = 0 to y"),
        (_DEFINITE, "integrate x from 0 to 1"),
        (_DEFINITE, "diff x"), (_DEFINITE, "solve x = 0"), (_DEFINITE, "x"), (_DEFINITE, ""),
        (_INDEFINITE, "double integrate x dy dx"),  # order swapped
        (_INDEFINITE, "double integrate x dx dz"),
        (_INDEFINITE, "double integrate 2*x dx dy"),
        (_INDEFINITE, "triple integrate x dx dy dz"),
        (_INDEFINITE, "multiple integrate x dx dy dz"),
        (_INDEFINITE, "integrate x dx"),
        (_INDEFINITE, "double integrate x dx dy from 0 to 1, 0 to 1"),  # bounds invented
        (_INDEFINITE, "partial x wrt x, y"),
    ],
)
def test_tampered_translation_is_never_accepted(latex: str, tampered: str, monkeypatch) -> None:
    _parse(latex)
    original = latex_module.latex_to_mathbridge
    monkeypatch.setattr(  # the whole command only, not the parts re-read for the cross-check
        latex_module, "latex_to_mathbridge", lambda text: tampered if text.startswith(r"\i") else original(text)
    )
    with pytest.raises(ValueError):
        parse_safe_latex(latex)


def test_tampered_translation_still_meets_the_limits(monkeypatch) -> None:
    huge = "double integrate " + "x + " * 5000 + "x dx dy"
    monkeypatch.setattr(latex_module, "latex_to_mathbridge", lambda text: huge)
    with pytest.raises(LimitExceededError) as info:
        parse_safe_latex(_INDEFINITE)
    assert info.value.limit_name == "max_input_length"


# ---------------------------------------------------------------------------
# Resource limits
# ---------------------------------------------------------------------------

_NAMES = "xyzuvwt"


def _integral(order: int, definite: bool, integrand: str = "1") -> str:
    signs = (r"\int_{0}^{1}" if definite else r"\int") * order
    return f"{signs} {integrand} " + " ".join(f"d{name}" for name in _NAMES[:order])


@pytest.mark.parametrize("definite", [True, False])
def test_orders_two_to_six_and_seven(definite: bool) -> None:
    for order in range(2, 7):
        command = _parse(_integral(order, definite))
        assert command.variables == tuple(Symbol(name) for name in _NAMES[:order])
        assert command.multi_bounds == (((0, 1),) * order if definite else ())
    with pytest.raises(LimitExceededError) as info:
        parse_safe_latex(_integral(7, definite))
    assert info.value.limit_name == "max_integral_order"


@pytest.mark.parametrize("latex", [
    r"\iiiint\iiint x " + " ".join(f"d{n}" for n in _NAMES), r"\iiint\iiint\int x", r"\iiiint\iiiint x dx",
    r"\int x \iiiint\iint x dx", r"\int" * 99 + " x dx", r"\iint x " + " ".join(f"d{n}" for n in _NAMES),
    r"\iint x" + r" \, dx" * 90,
])
def test_order_limit_cannot_be_bypassed(latex: str) -> None:
    with pytest.raises(LimitExceededError) as info:
        parse_safe_latex(latex)
    assert info.value.limit_name == "max_integral_order"


def test_custom_order_limit() -> None:
    limits = ParserLimits(max_integral_order=2)
    _parse(_integral(2, True), limits)
    with pytest.raises(LimitExceededError):
        parse_safe_latex(_integral(3, True), limits)


def test_shared_token_budget_boundary() -> None:
    # Definite, order 2: 2 bound names + 2 names of 'wrt x, y' + 3 bounds of 1 token = 7 tokens;
    # a sum of k ones has 2k - 1 tokens (always odd), and '-1' instead of '1' adds one.
    def latex(integrand: str, upper: str) -> str:
        return rf"\int_{{0}}^{{1}}\int_{{0}}^{{{upper}}} {integrand} dx dy"

    ones = "+".join(["1"] * 97)  # 193 tokens
    fits = "+".join(["1"] * 50)  # 99 tokens: 7 + 193 + 99 = 299
    assert _parse(latex(ones, fits)).multi_bounds[0] == (0, 50)
    assert _parse(latex(ones, "-" + fits)).multi_bounds[0] == (0, 48)  # exactly 300
    with pytest.raises(LimitExceededError) as info:
        parse_safe_latex(latex("-" + ones, "-" + fits))  # 301, although each part is far below 300
    assert info.value.limit_name == "max_tokens"

    # Indefinite: 2 names + integrand
    assert _parse(rf"\iint -{'+'.join(['1'] * 149)} dx dy").expression == 147  # 2 + 298 = 300
    with pytest.raises(LimitExceededError):
        parse_safe_latex(rf"\iint {'+'.join(['1'] * 150)} dx dy")  # 2 + 299 = 301


_PLACES = [
    r"\iint PART \, dx \, dy", r"\int_{0}^{1}\int_{0}^{1} PART \, dx \, dy",
    r"\int_{PART}^{1}\int_{0}^{1} x \, dx \, dy", r"\int_{0}^{PART}\int_{0}^{1} x \, dx \, dy",
    r"\int_{0}^{1}\int_{PART}^{1} x \, dx \, dy", r"\int_{0}^{1}\int_{0}^{PART} x \, dx \, dy",
]


@pytest.mark.parametrize("place", _PLACES)
@pytest.mark.parametrize(
    "allowed, refused",
    [
        ("a^{100}", "a^{101}"), ("1" * 50, "1" * 51), ("10^{99}", "10^{100} \\cdot 10^{100} \\cdot 9^{9^{9}}"),
        ("(" * 15 + "a" + ")" * 15, "{" * 21 + "a" + "}" * 21),
        ("(10^{50})^{19}", "(10^{50})^{20}"),  # 951 and 1001 digits
    ],
)
def test_limits_apply_in_every_part(place: str, allowed: str, refused: str) -> None:
    _parse(place.replace("PART", allowed))
    with pytest.raises(LimitExceededError):
        parse_safe_latex(place.replace("PART", refused))


@pytest.mark.parametrize("place", _PLACES)
def test_parser_depth_limit_applies(place: str) -> None:
    limits = ParserLimits(max_depth=5)
    with pytest.raises(LimitExceededError):
        parse_safe_latex(place.replace("PART", "(" * 8 + "a" + ")" * 8), limits)


@pytest.mark.parametrize("place", _PLACES)
def test_undefined_values_are_rejected(place: str) -> None:
    with pytest.raises(UndefinedExpressionError):
        parse_safe_latex(place.replace("PART", r"\frac{1}{0}"))


_RUNNER = textwrap.dedent(
    """
    import json, resource, sys, time
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    sys.path.insert(0, REPO_ROOT)
    from mathbridge.parser.latex import parse_safe_latex
    results = []
    for text in json.loads(sys.stdin.read()):
        start = time.perf_counter()
        try:
            parse_safe_latex(text)
            outcome = "ok"
        except ValueError as exc:
            outcome = type(exc).__name__
        except Exception as exc:
            outcome = "UNEXPECTED " + type(exc).__name__ + ": " + str(exc)[:100]
        results.append([text[:80], outcome, time.perf_counter() - start])
    print(json.dumps(results))
    """
)
_HEAVY = [
    *(place.replace("PART", part) for place in _PLACES for part in (
        "9^{9^{9}}", "((10^{99})^{99})^{99}", "(x+1)^{100}(y+1)^{100}", "2^{2^{2^{2^{2^{2}}}}}", "x^{" * 15 + "2" + "}" * 15,
        r"\sqrt{" * 15 + "x" + "}" * 15, "+".join(["x^{99}"] * 40), "|x|" * 60, "e^{" * 15 + "9" + "}" * 15)),
    r"\int_{0}^{" + "9" * 45 + "}" + r"\int_{0}^{" + r"\frac{1}{7}+" * 30 + "1} x dx dy",
    r"\iint " + "d x " * 480, r"\iint " + "d" * 1900, r"\iint x" + " " * 1900 + "dx dy", r"\iint x d" + " " * 1900 + "x dy",
    r"\int" * 99, r"\int_{0}^{1}" * 99, r"\int_{0}^{1}" * 6 + " x" + " dx" * 6, r"\iint" + "{" * 900, r"\iint" + "_" * 1900,
    r"\iint " + r"\log_{2} x" * 95 + " dx dy", r"\iint " + r"\sqrt[3]{x}" * 95 + "^2 dx dy", r"\iint " + r"\sin{" * 18 + "x" + "}" * 18
    + "^2 dx dy", r"\iint |" + r"\log_{2} x|" * 95 + " dx dy", r"\iint " + "[" * 19 + "x" + "]" * 19 + "{d} dx dy",
    r"\iint " + "{d}" * 600, r"\iint " + "a" * 1900 + " dx dy", r"\iint " + "to " * 600 + "dx dy", r"\int_{0}^{1}" * 6 + "(x+1)^{100} "
    + " ".join(f"d{n}" for n in "xyzuvw"),
]


def test_heavy_inputs_finish_quickly_in_isolation() -> None:
    code = _RUNNER.replace("REPO_ROOT", repr(str(REPO_ROOT)))
    completed = subprocess.run(
        [sys.executable, "-I", "-c", code], input=json.dumps([text[:MAX_LATEX_LENGTH] for text in _HEAVY]),
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    results = json.loads(completed.stdout)
    assert len(results) == len(_HEAVY)
    for text, outcome, seconds in results:
        assert not outcome.startswith("UNEXPECTED"), (text, outcome)
        assert seconds < 2.0, (text, seconds)


# ---------------------------------------------------------------------------
# Seeded fuzzing
# ---------------------------------------------------------------------------

def _random_part(rng: random.Random, names: list[str]):
    """(LaTeX, SymPy value) of a random small expression; the value is built with SymPy objects."""
    number = rng.randint(1, 9)
    if not names or rng.random() < 0.3:
        return rng.choice([(str(number), Integer(number)), (rf"\frac{{{number}}}{{7}}", Rational(number, 7)), (r"\pi", pi)])
    name = rng.choice(names)
    symbol = Symbol(name)
    return rng.choice([
        (name, symbol), (f"-{name}", -symbol), (f"{name}^{number}", symbol**number), (f"1-{name}", 1 - symbol),
        (rf"\sqrt{{{name}}}", sqrt(symbol)), (rf"\frac{{{name}}}{{{number}}}", symbol / number),
        (rf"\sin({name})", sin(symbol)), (rf"{number}\left({name}+2\right)", number * (symbol + 2)),
    ])


def _random_integral(rng: random.Random):
    """(signs, integrand, letters, expected): outer bounds use only variables further out."""
    outer_to_inner = rng.sample("xyzuvw", rng.randint(2, 6))
    signs, bounds = [], []
    for index, _ in enumerate(outer_to_inner):
        (low, low_value), (high, high_value) = (_random_part(rng, outer_to_inner[:index]) for _ in range(2))
        scripts = [f"_{{{low}}}", f"^{{{high}}}"]
        rng.shuffle(scripts)
        signs.append(r"\int" + "".join(scripts))
        bounds.append((low_value, high_value))
    integrand, value = _random_part(rng, outer_to_inner)
    letters = outer_to_inner[::-1]
    return signs, integrand, letters, (value, tuple(Symbol(n) for n in letters), tuple(bounds[::-1]))


def _write(rng: random.Random, signs: list[str], integrand: str, letters: list[str]) -> str:
    spaces = ["", " ", r"\,", r"\!", r"\; ", "\n", r"\quad "]
    gaps = [" ", r"\,", r" \, ", r"\;", r"\quad ", "\n"]
    text = "".join(sign + rng.choice(spaces) for sign in signs) + " " + integrand
    return text + "".join(rng.choice(gaps) + rng.choice(["d", r"\mathrm{d}"]) + name for name in letters)


@pytest.mark.parametrize("seed", range(8))
def test_fuzz_known_integrals_and_structural_mutations(seed: int) -> None:
    rng = random.Random(4300 + seed)
    for _ in range(40):
        signs, integrand, letters, expected = _random_integral(rng)
        latex = _write(rng, signs, integrand, letters)
        command = _parse(latex)
        assert (command.expression, command.variables, command.multi_bounds) == expected, latex

        spare = next(name for name in "xyzuvwt" if name not in letters)
        broken = [
            (signs, letters[1:]), (signs, letters[:-1]), (signs, letters + [letters[0]]),
            (signs, [letters[1]] + letters[1:]), (signs[1:] + [r"\int"], letters),
            (signs[:-1] + [r"\iint"], letters), ([signs[0] + "_{0}"] + signs[1:], letters),
        ]
        if len(signs) > 2:  # with two signs one sign is left: a single integral
            broken.append((signs[1:], letters))
        if len(letters) < 6:
            broken.append((signs, letters + [spare]))
        for bad_signs, bad_letters in broken:
            bad = _write(rng, bad_signs, integrand, bad_letters)
            with pytest.raises((MathSyntaxError, LimitExceededError)):  # limit: a 7th differential
                parse_safe_latex(bad)

        # Another order of the differentials: kept with the bounds at their place, or rejected.
        shuffled = rng.sample(letters, len(letters))
        try:
            command = _parse(_write(rng, signs, integrand, shuffled))
        except MathSyntaxError:
            continue
        assert command.variables == tuple(Symbol(name) for name in shuffled)
        assert command.multi_bounds == expected[2]


@pytest.mark.parametrize("seed", range(4))
def test_fuzz_random_edits_fail_safely(seed: int) -> None:
    rng = random.Random(4400 + seed)
    pieces = list(r"xyd01{}()_^,=+-/ '&") + [r"\int", r"\iint", r"\,", r"\frac", r"\mathrm{d}", "dx", "to ", r"\theta", "\\", "\0", "é"]
    for _ in range(250):
        signs, integrand, letters, _ = _random_integral(rng)
        text = _write(rng, signs, integrand, letters)
        for _ in range(rng.randint(1, 3)):
            start = rng.randrange(len(text))
            text = text[:start] + rng.choice(pieces + [""]) + text[start + rng.randint(0, 2):]
        try:
            result = parse_safe_latex(text)
        except ValueError:
            continue
        if result.kind == "command" and result.value.operation == "multi_integrate":
            command = result.value
            assert len(command.variables) == len(set(command.variables)) <= 6
            assert len(command.multi_bounds) in (0, len(command.variables))
            # no sign and no bound was dropped or invented
            assert sum(len(sign) for sign in re.findall(r"\\(i{1,4})nt", text)) == len(command.variables), text
            scripted = re.match(r"(?:\s|\\,)*\\i+nt(?:\s|\\[,!])*[_^]", text) is not None
            assert bool(command.multi_bounds) == scripted, text


# ---------------------------------------------------------------------------
# Single integrals are unchanged
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "latex, translated",
    [
        (r"\int x \, dx", "integrate x wrt x"), (r"\int_0^1 x^2 dx", "integrate x^(2) from 0 to 1 wrt x"),
        (r"\int x^{2}", "integrate x^(2)"), (r"\int_{a}^{b} x \, dy", "integrate x from a to b wrt y"),
    ],
)
def test_single_integrals_are_unchanged(latex: str, translated: str) -> None:
    result = parse_safe_latex(latex)
    assert (result.translated, result.value.operation, result.value.multi_bounds) == (translated, "integrate", ())
