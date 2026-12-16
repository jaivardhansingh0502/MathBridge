"""Regression tests: decimal zero must pass the builder's Float magnitude check.

SymPy's Float(0.0) != 0 is True, so a '!= 0' guard let decimal zero reach the
"too small" check and '0.0' was rejected as having more than 1000 digits.
Expected values are built with SymPy constructors, not by the parser under test.
"""

from __future__ import annotations

import pytest
from sympy import Float, Integer, Symbol

from mathbridge.parser import grammar as g
from mathbridge.parser.builder import build, parse_safe_expression
from mathbridge.parser.limits import LimitExceededError, ParserLimits

x = Symbol("x")


@pytest.mark.parametrize("text", ["0.0", "-0.0", "0.00", "0e0", "0.0e5", "0.", ".0", "0E-7"])
def test_decimal_zero_literals_are_accepted(text: str) -> None:
    value = parse_safe_expression(text)
    assert value.is_zero is True
    assert value == Float(0.0) or value == Integer(0)


@pytest.mark.parametrize(
    ("text", "expected"),
    [("1.5 - 1.5", Integer(0)), ("0.5*0.0", Integer(0)), ("(0.0)^2", Float(0.0)), ("0.0*x", Integer(0)),
     ("x + 0.0", x), ("sin(0.0)", Integer(0)), ("0.0/2.5", Float("0.0") / Float("2.5"))],
)
def test_computed_decimal_zero_is_accepted(text: str, expected) -> None:
    value = parse_safe_expression(text)
    assert value == expected
    if not value.free_symbols:
        assert value.is_zero is True


@pytest.mark.parametrize(
    ("text", "expected"),
    [("0.001", Float("0.001")), ("1e-999", Float("1e-999")), ("-1e-999", Float("-1e-999")), ("2.5e-10", Float("2.5e-10"))],
)
def test_small_nonzero_decimals_are_accepted(text: str, expected) -> None:
    value = parse_safe_expression(text)
    assert value == expected and value.is_zero is False


@pytest.mark.parametrize("text", ["1e-1000", "1e999*10.0", "1e-999/10.0", "1e-999*1e-999", "1e1000", "1e-1051"])
def test_oversized_and_undersized_values_are_still_rejected(text: str) -> None:
    with pytest.raises(LimitExceededError):
        parse_safe_expression(text)


def test_builder_layer_alone_accepts_zero_and_rejects_tiny_values() -> None:
    # The builder is the second guard: check it without the AST size pre-check.
    assert build(g.Number("0.0")).is_zero is True
    assert build(g.Negate(g.Number("0.0"))).is_zero is True
    small = ParserLimits(max_result_digits=5)
    assert build(g.Number("0.000"), small).is_zero is True
    with pytest.raises(LimitExceededError):
        build(g.Number("1e-6"), small)
    with pytest.raises(LimitExceededError):
        build(g.Number("1e6"), small)
