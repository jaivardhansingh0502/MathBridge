"""Resource-limit tests for the safe parser.

Each limit is tested at its boundary (allowed) and just past it (rejected).
These are PARSER limits only; solver CPU/memory/time limits are Task 02C.
"""

import dataclasses
import math
import time

import pytest
from sympy import Float, Integer, Pow, Symbol, factorial

from mathbridge.parser.builder import parse_safe_expression
from mathbridge.parser.limits import DEFAULT_LIMITS, LimitExceededError, ParserLimits

x = Symbol("x")


def _rejected(text: str, limit_name: str, limits: ParserLimits = DEFAULT_LIMITS) -> None:
    start = time.perf_counter()
    with pytest.raises(LimitExceededError) as error:
        parse_safe_expression(text, limits)
    assert error.value.limit_name == limit_name
    assert time.perf_counter() - start < 0.5, "limit check must be fast"


def test_defaults_match_task_02a_proposal() -> None:
    assert DEFAULT_LIMITS == ParserLimits(
        max_input_length=1000,
        max_tokens=300,
        max_depth=30,
        max_number_digits=50,
        max_exponent=100,
        max_result_digits=1000,
    )


def test_limits_are_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        DEFAULT_LIMITS.max_exponent = 10**9  # type: ignore[misc]


def test_limit_errors_are_value_errors() -> None:
    assert issubclass(LimitExceededError, ValueError)


# -- input length -------------------------------------------------------------


def test_input_length_boundary() -> None:
    assert parse_safe_expression("x" + " " * 999) == x
    _rejected("x" + " " * 1000, "max_input_length")


# -- token count --------------------------------------------------------------


def test_token_count_boundary() -> None:
    at_limit = "-x" + "+x" * 149  # 2 + 298 = 300 tokens
    assert parse_safe_expression(at_limit) == 148 * x
    _rejected("-" + at_limit, "max_tokens")


# -- nesting depth ------------------------------------------------------------


@pytest.mark.parametrize(
    ("make", "expected"),
    [
        (lambda n: "(" * n + "x" + ")" * n, x),
        (lambda n: "sin(" * n + "0" + ")" * n, Integer(0)),
        (lambda n: "-" * n + "x", x),
    ],
    ids=["brackets", "function calls", "unary signs"],
)
def test_depth_boundary(make, expected) -> None:
    result = parse_safe_expression(make(30))
    assert result in {expected, -expected}
    _rejected(make(31), "max_depth")


def test_power_tower_depth() -> None:
    assert isinstance(parse_safe_expression("x" + "^x" * 30), Pow)
    _rejected("x" + "^x" * 31, "max_depth")


def test_deep_input_never_hits_python_recursion_limit() -> None:
    _rejected("-" * 299 + "x", "max_depth")
    _rejected("(" * 149 + "x" + ")" * 149, "max_depth")


# -- numeric literals -----------------------------------------------------------


def test_number_digit_boundary() -> None:
    assert parse_safe_expression("1" * 50) == Integer("1" * 50)
    _rejected("1" * 51, "max_number_digits")


def test_scientific_and_decimal_digits_count_too() -> None:
    fifty_digits = parse_safe_expression("1." + "0" * 49)
    assert float(fifty_digits) == 1.0
    assert fifty_digits == Float("1." + "0" * 49)  # typed precision kept, as in the old parser
    _rejected("1." + "0" * 50, "max_number_digits")
    _rejected("1" * 49 + "e10", "max_number_digits")


def test_superscript_digits_are_limited() -> None:
    _rejected("x" + "⁹" * 51, "max_number_digits")


# -- exponents ------------------------------------------------------------------


@pytest.mark.parametrize("text", ["x^100", "x^-100", "2^100", "x^(1/2)", "x^y", "x^pi", "e^x", "(x+1)^100"])
def test_exponents_within_limit(text: str) -> None:
    parse_safe_expression(text)


@pytest.mark.parametrize("text", ["x^101", "x^-101", "x^(50*3)", "x^(10^3)", "x^(100*pi)", "2^1000", "x^1e3"])
def test_exponents_over_limit(text: str) -> None:
    _rejected(text, "max_exponent")


def test_power_is_not_expanded_by_the_parser() -> None:
    # Parsing keeps (x+1)^100 as one power; expanding it is solver work (Task 02C limits).
    result = parse_safe_expression("(x+1)^100")
    assert result == Pow(x + 1, 100)


# -- size of constant results ----------------------------------------------------


def test_integer_result_digit_boundary() -> None:
    assert parse_safe_expression("(10^10)^99 * 10^9") == Integer(10) ** 999  # 1000 digits
    _rejected("(10^10)^99 * 10^10", "max_result_digits")  # 1001 digits


def test_factorial_boundary_from_independent_digit_count() -> None:
    n_max = max(n for n in range(1, 600) if len(str(math.factorial(n))) <= 1000)
    assert parse_safe_expression(f"{n_max}!") == factorial(n_max)
    _rejected(f"{n_max + 1}!", "max_result_digits")


@pytest.mark.parametrize(
    ("text", "limit_name"),
    [
        ("9^9^9", "max_exponent"),
        ("9^9^9^9", "max_exponent"),
        ("2^2^2^2^2", "max_exponent"),
        ("((2^100)^100)", "max_result_digits"),
        ("(10!)!", "max_result_digits"),
        ("(10^40)!", "max_result_digits"),
        ("(100.5)! * (10^10)^99", "max_result_digits"),
        ("1e5000", "max_result_digits"),
        ("1e-5000", "max_result_digits"),
        ("(2^100)^10 * (2^100)^10 * (2^100)^10 * (2^100)^10", "max_result_digits"),
    ],
)
def test_oversized_values_are_rejected_without_computing_them(text: str, limit_name: str) -> None:
    _rejected(text, limit_name)


@pytest.mark.parametrize(
    ("text", "expected"),
    [("(3!)!", Integer(720)), ("100!", factorial(100)), ("2^100", Integer(2) ** 100), ("1e300", Float("1e300"))],
)
def test_large_but_allowed_values(text: str, expected) -> None:
    assert parse_safe_expression(text) == expected


# -- configurability -------------------------------------------------------------


def test_custom_limits() -> None:
    relaxed = ParserLimits(max_exponent=200)
    assert parse_safe_expression("x^150", relaxed) == x**150
    _rejected("x^150", "max_exponent")  # defaults unchanged
    strict = ParserLimits(max_input_length=5)
    _rejected("x + 1 + 2", "max_input_length", strict)
