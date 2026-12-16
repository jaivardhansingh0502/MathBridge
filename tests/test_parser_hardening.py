"""Task 02B-1R: regression tests for resource-limit bypasses found in the pre-commit review.

Inputs that used to hang (or could hang again after a regression) are never parsed inside the
pytest process: they run in a separate, isolated Python process with a hard wall-clock timeout
and a CPU-time rlimit, so a regression fails the test instead of freezing the suite.

Expected values are derived independently with plain Python integers / SymPy constructors,
never by calling the parser under test.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from sympy import Float, Integer, Rational, Symbol, sqrt

from mathbridge.parser import grammar as g
from mathbridge.parser.builder import build, parse_safe_equation, parse_safe_expression
from mathbridge.parser.limits import (
    DEFAULT_LIMITS,
    LimitExceededError,
    ParserLimits,
    UndefinedExpressionError,
)
from mathbridge.parser.tokenizer import AmbiguousNotationError, MathSyntaxError

REPO_ROOT = Path(__file__).resolve().parents[1]
x = Symbol("x")

# ---------------------------------------------------------------------------
# Isolated runner: separate process, wall-clock timeout, CPU rlimit
# ---------------------------------------------------------------------------

_RUNNER = textwrap.dedent(
    """
    import json, resource, sys, time
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_SECONDS, CPU_SECONDS))
    sys.path.insert(0, REPO_ROOT)
    from mathbridge.parser.builder import parse_safe_expression
    results = []
    for text in json.loads(sys.stdin.read()):
        start = time.perf_counter()
        try:
            parse_safe_expression(text)
            outcome, detail = "ok", ""
        except ValueError as exc:
            outcome, detail = type(exc).__name__, getattr(exc, "limit_name", "")
        except Exception as exc:
            outcome, detail = "UNEXPECTED " + type(exc).__name__, str(exc)[:200]
        results.append([text, outcome, detail, time.perf_counter() - start])
    print(json.dumps(results))
    """
)


def _run_isolated(texts: list[str], timeout: float = 60.0) -> list[list]:
    code = _RUNNER.replace("CPU_SECONDS", str(int(timeout))).replace("REPO_ROOT", repr(str(REPO_ROOT)))
    try:
        completed = subprocess.run(
            [sys.executable, "-I", "-c", code],
            input=json.dumps(texts),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"Parser did not finish within {timeout}s (possible resource-limit bypass)")
    assert completed.returncode == 0, completed.stderr[-2000:]
    return json.loads(completed.stdout)


# Each of these used to hang, take seconds, or crash with a non-ValueError in 02B-1.
_FORMER_BYPASSES = {
    # scientific-notation exponent: Fraction("1e999999999") built a billion-digit integer
    "1e999999999": "max_result_digits",
    "1e-99999999": "max_result_digits",
    "2*1e9999999": "max_result_digits",
    # function results were "unknown", so huge values slipped past every check
    "2^abs(10^50)": "max_exponent",
    "2^floor(10^50)": "max_exponent",
    "2^max(10^50, 1)": "max_exponent",
    "2^sqrt(10^60)": "max_exponent",
    "abs(10^50)!": "max_result_digits",
    "abs(10^5)!": "max_result_digits",
    "ceil(10^7/3)!": "max_result_digits",
    # exact fractions whose value stays near 1 while numerator/denominator explode
    "((1+1/7^100)^100)^100": "max_result_digits",
    "(((1.000001)^100)^100)^100": "max_result_digits",
    "(1+1/3^90)^100": "max_result_digits",
    # factorial of huge integers raised OverflowError (not a ValueError)
    "((10^100)^4)!": "max_result_digits",
    "1e400!": "max_result_digits",
    # exponential functions evaluated numerically by SymPy
    "exp(1.0e999)": "max_result_digits",
    "exp(exp(100.0))": "max_result_digits",
    "cosh(10^5)": "max_result_digits",
    "sinh(-10^5)": "max_result_digits",
    # SymPy merges nested/multiplied powers into one bigger exponent
    "((x^100)^100)^100": "max_exponent",
    "x^100*x^100": "max_exponent",
}


def test_former_bypasses_are_rejected_quickly_in_an_isolated_process() -> None:
    results = _run_isolated(list(_FORMER_BYPASSES))
    for text, outcome, detail, seconds in results:
        assert outcome == "LimitExceededError", f"{text!r}: {outcome} {detail}"
        assert detail == _FORMER_BYPASSES[text], f"{text!r}: limit {detail}"
        assert seconds < 1.0, f"{text!r} took {seconds:.2f}s"


_FUZZ_ATOMS = (
    "(10^10)^99", "(10^10)^9", "7^100", "(1/7^100)", "1.000001", "1e999", "1e-999", "450", "10^5",
    "100", "2", "3.5", "x", "pi", "e", "I", "oo",
)
_FUZZ_FUNCTIONS = ("abs", "floor", "ceil", "sqrt", "cbrt", "exp", "cosh", "sinh", "sign", "sin", "log")


def _fuzz_expression(rng: random.Random, depth: int) -> str:
    """Random but well-formed expression, so most inputs reach the limit checks and the builder."""
    if depth == 0 or rng.random() < 0.25:
        return rng.choice(_FUZZ_ATOMS)
    inner = _fuzz_expression(rng, depth - 1)
    kind = rng.randrange(6)
    if kind == 0:
        return f"{rng.choice(_FUZZ_FUNCTIONS)}({inner})"
    if kind == 1:
        return f"{rng.choice(('max', 'min'))}({inner}, {_fuzz_expression(rng, depth - 1)})"
    if kind == 2:
        return f"({inner})^({_fuzz_expression(rng, depth - 1)})"
    if kind == 3:
        return f"({inner})^{rng.choice(('2', '10', '99', '100', '-100'))}"
    if kind == 4:
        return f"({inner})!"
    return f"({inner}){rng.choice('+-*/')}({_fuzz_expression(rng, depth - 1)})"


def test_random_nested_big_expressions_never_hang_or_crash() -> None:
    rng = random.Random(20261216)
    texts = [_fuzz_expression(rng, rng.randint(1, 5)) for _ in range(800)]
    results = _run_isolated(texts, timeout=120.0)
    outcomes = {outcome for _, outcome, _, _ in results}
    for text, outcome, detail, seconds in results:
        assert not outcome.startswith("UNEXPECTED"), f"{text!r}: {outcome} {detail}"
        assert seconds < 1.0, f"{text!r} took {seconds:.2f}s"
    # the generator must really exercise the limits and the builder, not just syntax errors
    assert {"ok", "LimitExceededError"} <= outcomes


# ---------------------------------------------------------------------------
# Scientific notation
# ---------------------------------------------------------------------------


def test_scientific_notation_exponent_boundary() -> None:
    assert parse_safe_expression("1e999") == Float("1e999")
    assert parse_safe_expression("1e-999") == Float("1e-999")
    for text in ["1e1000", "1e-1000", "1e1051", "1e-1051"]:
        with pytest.raises(LimitExceededError) as caught:
            parse_safe_expression(text)
        assert caught.value.limit_name == "max_result_digits"


# ---------------------------------------------------------------------------
# Exact fraction size
# ---------------------------------------------------------------------------


def test_exact_fraction_size_boundary() -> None:
    # (1 + 7^-100)^10 = (7^100 + 1)^10 / 7^1000; 7^1000 has 846 digits: allowed
    assert parse_safe_expression("(1+1/7^100)^10") == Rational((7**100 + 1) ** 10, 7**1000)
    # ^12 needs a 1015-digit denominator: rejected although the value is about 1
    with pytest.raises(LimitExceededError) as caught:
        parse_safe_expression("(1+1/7^100)^12")
    assert caught.value.limit_name == "max_result_digits"


# ---------------------------------------------------------------------------
# Function results are now estimated
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2^abs(-100)", Integer(2**100)),
        ("abs(-3)!", Integer(6)),
        ("floor(7/2)!", Integer(6)),
        ("ceil(5/2)^2", Integer(9)),
        ("max(2, 3)^min(4, 5)", Integer(81)),
        ("sqrt(16)!", Integer(24)),
        ("sign(-5)^3", Integer(-1)),
        ("exp(0)", Integer(1)),
        ("cosh(0)", Integer(1)),
    ],
)
def test_size_preserving_functions_still_work(text: str, expected) -> None:
    assert parse_safe_expression(text) == expected


def test_exponential_growth_boundary() -> None:
    # exp(2300) ~ 7.5e998 (999 digits); exp(2310) ~ 1.5e1003
    assert abs(parse_safe_expression("exp(2300.0)") / Float("7.538906854065541e998") - 1) < 1e-12
    for text in ["exp(2310.0)", "exp(-2310.0)", "exp(exp(100))"]:
        with pytest.raises(LimitExceededError):
            parse_safe_expression(text)


def test_symbolic_exponential_functions_are_unchanged() -> None:
    from sympy import cosh, exp

    assert parse_safe_expression("exp(x)") == exp(x)
    assert parse_safe_expression("cosh(2x)") == cosh(2 * x)


# ---------------------------------------------------------------------------
# Merged symbolic powers
# ---------------------------------------------------------------------------


def test_merged_symbolic_power_boundary() -> None:
    assert parse_safe_expression("(x^10)^10") == x**100
    assert parse_safe_expression("x^50*x^50") == x**100
    for text in ["(x^10)^11", "x^60*x^50", "x^-60*x^-50"]:
        with pytest.raises(LimitExceededError) as caught:
            parse_safe_expression(text)
        assert caught.value.limit_name == "max_exponent"


# ---------------------------------------------------------------------------
# Builder is an independent second layer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("node", "limit_name"),
    [
        (g.Power(g.Number("2"), g.Number("1000")), "max_exponent"),
        (g.Power(g.Number("12345678901234567890"), g.Number("100")), "max_result_digits"),
        (g.Factorial(g.Number("100000")), "max_result_digits"),
        (g.Factorial(g.Number("10000000")), "max_result_digits"),
        (g.Call("abs", (g.Power(g.Number("10"), g.Number("100")),)), None),  # allowed: 101 digits
    ],
)
def test_builder_checks_without_the_estimator(node, limit_name) -> None:
    if limit_name is None:
        assert build(node) == Integer(10**100)
        return
    with pytest.raises(LimitExceededError) as caught:
        build(node)  # check_constant_sizes deliberately skipped
    assert caught.value.limit_name == limit_name


# ---------------------------------------------------------------------------
# Unexpected exceptions become stable, user-safe errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["max(I, 1)", "min(oo, x, I)", "max(I, 2I)"])
def test_sympy_internal_errors_are_wrapped(text: str) -> None:
    with pytest.raises(UndefinedExpressionError) as caught:
        parse_safe_expression(text)
    assert "comparable" not in str(caught.value)


# ---------------------------------------------------------------------------
# Public entry-point validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_limits", [None, {}, "DEFAULT", 5])
def test_limits_argument_must_be_parser_limits(bad_limits) -> None:
    for entry in (parse_safe_expression, parse_safe_equation):
        with pytest.raises(TypeError):
            entry("x = 1" if entry is parse_safe_equation else "x", bad_limits)


@pytest.mark.parametrize(
    "fields",
    [{"max_tokens": 0}, {"max_depth": -1}, {"max_exponent": True}, {"max_result_digits": 1.5}, {"max_input_length": "9"}],
)
def test_parser_limits_values_are_validated(fields) -> None:
    with pytest.raises(TypeError):
        ParserLimits(**fields)


def test_string_subclasses_cannot_change_what_is_parsed() -> None:
    class Sneaky(str):
        def __getitem__(self, index):  # pragma: no cover - must never be called
            raise AssertionError("parser used the subclass")

        def __len__(self):  # pragma: no cover - must never be called
            raise AssertionError("parser used the subclass")

    assert parse_safe_expression(Sneaky("2x + 1")) == 2 * x + 1


@pytest.mark.parametrize("bad", [None, 5, b"x+1", ["x"]])
def test_non_text_input_is_rejected(bad) -> None:
    with pytest.raises(MathSyntaxError):
        parse_safe_expression(bad)


def test_default_limits_object_is_unchanged_by_parsing() -> None:
    before = DEFAULT_LIMITS
    parse_safe_expression("2^100 + abs(-3)!")
    assert DEFAULT_LIMITS is before and DEFAULT_LIMITS == ParserLimits()


# ---------------------------------------------------------------------------
# Root-sign ambiguity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["√2x", "√x y", "√2√3", "√2(x+1)", "√x sin(x)", "∛8x"])
def test_root_followed_by_an_implied_product_is_ambiguous(text: str) -> None:
    with pytest.raises(AmbiguousNotationError):
        parse_safe_expression(text)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("√(2x)", sqrt(2 * x)),
        ("(√2)x", sqrt(2) * x),
        ("√(2)x", sqrt(2) * x),
        ("2√3", 2 * sqrt(3)),
        ("√x + 1", sqrt(x) + 1),
        ("√x*y", sqrt(x) * Symbol("y")),
    ],
)
def test_unambiguous_roots_still_work(text: str, expected) -> None:
    assert parse_safe_expression(text) == expected
