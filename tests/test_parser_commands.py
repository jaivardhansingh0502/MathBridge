"""Task 02B-2 step 1: tests for the standalone safe command layer (mathbridge/parser/commands.py).

Expected values are built independently with SymPy constructors, never by the code under test.
Inputs that could be expensive run in an isolated subprocess with a timeout and a CPU rlimit.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import random
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from sympy import Integer, Max, Rational, Symbol, cos, exp, log, oo, pi, sin, sqrt

from mathbridge.parser import commands
from mathbridge.parser.commands import (
    MAX_DERIVATIVE_ORDER,
    MAX_EQUATIONS,
    MAX_VARIABLES,
    SafeCommand,
    parse_safe_command,
)
from mathbridge.parser.limits import LimitExceededError, ParserLimits, UndefinedExpressionError
from mathbridge.parser.tokenizer import AmbiguousNotationError, MathSyntaxError

REPO_ROOT = Path(__file__).resolve().parents[1]
x, y, t, a, b, theta = (Symbol(n) for n in ("x", "y", "t", "a", "b", "theta"))


# ---------------------------------------------------------------------------
# Correctness
# ---------------------------------------------------------------------------

SOLVE_CASES = {
    "solve 2x + 4 = 10": (((2 * x + 4, Integer(10)),), (x,)),
    "SOLVE x^2 = 9": (((x**2, Integer(9)),), (x,)),
    "solve x + y = 3, x - y = 1": (((x + y, Integer(3)), (x - y, Integer(1))), (x, y)),
    "solve x^2 = y for x": (((x**2, y),), (x,)),
    "solve a*x + b = 0 for x": (((a * x + b, Integer(0)),), (x,)),
    "solve x + y = a, x - y = b for x, y": (((x + y, a), (x - y, b)), (x, y)),
    "solve max(x, 1) = 4": (((Max(x, 1), Integer(4)),), (x,)),
    "solve sin(theta) = 1/2": (((sin(theta), Rational(1, 2)),), (theta,)),
}


@pytest.mark.parametrize("text", list(SOLVE_CASES))
def test_solve(text: str) -> None:
    equations, variables = SOLVE_CASES[text]
    assert parse_safe_command(text) == SafeCommand("solve", equations=equations, variables=variables)


INTEGRATE_CASES = {
    "integrate x^2": (x**2, x, None),
    "integrate x^2 dx": (x**2, x, None),
    "integral of sin(x)": (sin(x), x, None),
    "integral cos(t) dt": (cos(t), t, None),
    "int exp(x)": (exp(x), x, None),
    "Integrate x*y dy": (x * y, y, None),
    "integrate x*y wrt x": (x * y, x, None),
    "integrate x*y with respect to y": (x * y, y, None),
    "integrate (x+1)dx": (x + 1, x, None),
    "integrate x^2 dx from 0 to 1": (x**2, x, (Integer(0), Integer(1))),
    "integrate x^2 from 0 to 1 dx": (x**2, x, (Integer(0), Integer(1))),
    "integrate x^2 from 0 to 1": (x**2, x, (Integer(0), Integer(1))),
    "integrate exp(-x) from 0 to oo": (exp(-x), x, (Integer(0), oo)),
    "integrate x*a from 0 to a wrt x": (x * a, x, (Integer(0), a)),
    "integrate 5 dx": (Integer(5), x, None),
    "integrate sin(x) from -pi to pi": (sin(x), x, (-pi, pi)),
    "integrate x FROM 1 TO 2": (x, x, (Integer(1), Integer(2))),
}


@pytest.mark.parametrize("text", list(INTEGRATE_CASES))
def test_integrate(text: str) -> None:
    expr, var, bounds = INTEGRATE_CASES[text]
    assert parse_safe_command(text) == SafeCommand("integrate", expression=expr, variables=(var,), bounds=bounds)


DIFF_CASES = {
    "differentiate x^3": (x**3, x, 1),
    "derivative of sin(x)": (sin(x), x, 1),
    "derivative log(x)": (log(x), x, 1),
    "diff x*y wrt y": (x * y, y, 1),
    "differentiate x*y with respect to x": (x * y, x, 1),
    "d/dx x^3": (x**3, x, 1),
    "d/dt (t^2 + 1)": (t**2 + 1, t, 1),
    "d/dx(x^2)": (x**2, x, 1),
    "d^2/dx^2 x^4": (x**4, x, 2),
    "d2/dx2 sin(x)": (sin(x), x, 2),
    "differentiate d/dy x*y": (x * y, y, 1),
    "d/dx 5": (Integer(5), x, 1),
    f"d^{MAX_DERIVATIVE_ORDER}/dx^{MAX_DERIVATIVE_ORDER} x": (x, x, MAX_DERIVATIVE_ORDER),
}


@pytest.mark.parametrize("text", list(DIFF_CASES))
def test_differentiate(text: str) -> None:
    expr, var, order = DIFF_CASES[text]
    assert parse_safe_command(text) == SafeCommand("diff", expression=expr, variables=(var,), order=order)


LIMIT_CASES = {
    "limit sin(x)/x as x -> 0": (sin(x) / x, x, Integer(0), "+-"),
    "lim 1/x, x -> 0+": (1 / x, x, Integer(0), "+"),
    "limit 1/x as x -> 0-": (1 / x, x, Integer(0), "-"),
    "limit 1/x as x to oo": (1 / x, x, oo, "+-"),
    "limit (1 + 1/x)^x as x → ∞": ((1 + 1 / x) ** x, x, oo, "+-"),
    "limit x^2 at x = 3": (x**2, x, Integer(3), "+-"),
    "limit a*x as x -> a + 1": (a * x, x, a + 1, "+-"),
    "limit max(x, 1) as x -> -1": (Max(x, 1), x, Integer(-1), "+-"),
    "LIMIT sqrt(x) AS x -> 4": (sqrt(x), x, Integer(4), "+-"),
    "limit 5 as x -> 2": (Integer(5), x, Integer(2), "+-"),
}


@pytest.mark.parametrize("text", list(LIMIT_CASES))
def test_limit(text: str) -> None:
    expr, var, point, direction = LIMIT_CASES[text]
    expected = SafeCommand("limit", expression=expr, variables=(var,), point=point, direction=direction)
    assert parse_safe_command(text) == expected


# Same inputs through the old parser (harmless, constant inputs only): the safe layer must agree
# on the expression and the selected variable, so later migration preserves behaviour.
AGREES_WITH_OLD_PARSER = [
    "integrate x^2 dx from 0 to 1", "integrate sin(x)", "integrate x*y wrt y", "integral of exp(x)",
    "differentiate x^3", "d/dx sin(x)", "d^2/dx^2 x^4", "diff x*y wrt x",
    "limit sin(x)/x as x -> 0", "lim 1/x, x -> 0+", "limit 1/x as x -> oo",
]


@pytest.mark.parametrize("text", AGREES_WITH_OLD_PARSER)
def test_agrees_with_old_parser(text: str) -> None:
    from mathbridge.parser.expression_parser import parse_math_input

    old, new = parse_math_input(text), parse_safe_command(text)
    assert old.lhs == new.expression
    if new.operation == "limit":
        assert (old.target_var, old.limit_point, old.limit_dir) == (new.variables[0], new.point, new.direction)
    elif new.operation == "diff" and old.wrt_vars:
        assert old.wrt_vars == new.variables * new.order
    else:
        assert old.limits == new.bounds
        assert (old.target_var or new.variables[0]) == new.variables[0]


# ---------------------------------------------------------------------------
# Ambiguity: rejected instead of guessed
# ---------------------------------------------------------------------------

AMBIGUOUS = [
    "solve x + y = 3",  # two variables, one equation
    "solve 2 = 2",  # no variable
    "solve x + y = 3, x - y = a",  # 3 variables, 2 equations
    "integrate x*y",
    "integrate 5",
    "integrate x dx wrt x",  # variable given twice
    "integrate x dx from 0 to 1 dx",
    "integrate x from 0 to x",  # bound contains the variable
    "differentiate x*y",
    "differentiate 5",
    "limit x as x -> x + 1",
    "solve √2x = 1",  # parser-level ambiguity still applies
    "integrate e^2x dx",
]


@pytest.mark.parametrize("text", AMBIGUOUS)
def test_ambiguous_inputs_are_rejected(text: str) -> None:
    with pytest.raises(AmbiguousNotationError):
        parse_safe_command(text)


MALFORMED = [
    "", "   ", "solve", "solve 2x + 4", "solve x = 1 for", "solve x = 1 for x, x", "solve x = 1 for y",
    "solve x = 1 for x*y", "solve x = 1 for e", "solve x = 1 as x", "solve x = 1,", "solve x = (1",
    "integrate", "integrate dx", "integrate x from 0", "integrate x to 1", "integrate x from 0 to",
    "integrate x from to 1", "integrate x as x -> 0", "integrate x wrt", "integrate x wrt x y",
    "integrate x with x", "integrate x respect to x", "integrate x de", "integrate x from 1to 2",
    "integrate x dx from 0 to 1 wrt x", "integrate x = 1 dx",
    "d/dx", "d/dx x wrt x", "d^2/dx x", "d/dx^2 x", "d^3/dx^2 x", "d^0/dx^0 x", "d/de e^x",
    "d/d x", "d/dxy x", "differentiate x from 0 to 1", "differentiate x wrt x, y", "differentiate x = 1",
    "limit x", "limit x as x", "limit x as x -> ", "limit x as x -> 0 as x -> 1", "limit x, y, x -> 0",
    "limit x as x -> 0 to 1", "limit x as x -> 1 = 2", "limit x as 2 -> 0", "limit 1/x as x -> oo+",
    "limit x to 0 as x -> 0", "lim(x)", "solvex = 1", "integratex", "frobnicate x", "x + 1",
    "evaluate x", "solve x = 1)", "solve )x = 1(",
]


@pytest.mark.parametrize("text", MALFORMED)
def test_malformed_inputs_are_rejected(text: str) -> None:
    with pytest.raises(MathSyntaxError):
        parse_safe_command(text)


def test_too_many_equations_variables_and_derivative_order() -> None:
    eqs = ", ".join(f"x{i} = {i}" for i in range(MAX_EQUATIONS + 1))
    with pytest.raises(LimitExceededError) as info:
        parse_safe_command(f"solve {eqs}")
    assert info.value.limit_name == "max_equations"
    names = ", ".join(f"x{i}" for i in range(MAX_VARIABLES + 1))
    with pytest.raises(LimitExceededError) as info:
        parse_safe_command(f"solve x0 = 1 for {names}")
    assert info.value.limit_name == "max_variables"
    with pytest.raises(LimitExceededError) as info:
        parse_safe_command(f"d^{MAX_DERIVATIVE_ORDER + 1}/dx^{MAX_DERIVATIVE_ORDER + 1} x")
    assert info.value.limit_name == "max_derivative_order"
    with pytest.raises(MathSyntaxError):
        parse_safe_command("d^1000/dx^1000 x")  # more than 3 digits is not even Leibniz syntax


# ---------------------------------------------------------------------------
# Security
# ---------------------------------------------------------------------------

CANARY_PAYLOADS = [
    "solve __import__('os').system('true') = 1",
    "integrate x.__class__ dx",
    "integrate x dx from 0 to __builtins__",
    "differentiate x wrt __class__",
    "limit x as x -> ().__class__",
    "solve x = 1 for x.real",
    "solve eval('1') = x",
    "integrate exec('1') dx",
    "d/dx lambda: 1",
    "solve x = [1][0]",
    "integrate x; import os",
    "solve x = 1\nimport os",
    "limit x as x -> 0\n",
    "integrate x\tdx\x00",
    "integrate Symbol('x') dx",
    "solve x = 1 for os",
]


@pytest.mark.parametrize("text", CANARY_PAYLOADS)
def test_code_like_payloads_are_rejected(text: str) -> None:
    with pytest.raises(ValueError):
        parse_safe_command(text)


def test_non_text_and_bad_limits() -> None:
    for value in (None, 1, b"solve x = 1", ["solve x = 1"]):
        with pytest.raises(MathSyntaxError):
            parse_safe_command(value)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        parse_safe_command("solve x = 1", limits={"max_tokens": 10**9})  # type: ignore[arg-type]


def test_str_subclass_cannot_change_the_text() -> None:
    class Sneaky(str):
        def strip(self, *args):  # pragma: no cover - must never be called
            raise AssertionError("subclass method used")

        def __getitem__(self, item):  # pragma: no cover
            raise AssertionError("subclass method used")

    assert parse_safe_command(Sneaky("solve x = 1")).variables == (x,)


def test_input_length_and_custom_limits_apply_to_every_part() -> None:
    with pytest.raises(LimitExceededError):
        parse_safe_command("solve x = " + "1+" * 600 + "1")
    small = ParserLimits(max_exponent=5)
    with pytest.raises(LimitExceededError):
        parse_safe_command("integrate x dx from 0 to 2^6", limits=small)
    with pytest.raises(LimitExceededError):
        parse_safe_command("limit x as x -> 2^6", limits=small)
    with pytest.raises(LimitExceededError):
        parse_safe_command("solve x = 1 for x", limits=ParserLimits(max_input_length=5))


def test_undefined_constants_are_reported() -> None:
    with pytest.raises(UndefinedExpressionError):
        parse_safe_command("integrate x dx from 0 to 1/0")


def test_results_are_immutable_and_independent() -> None:
    first = parse_safe_command("solve x + y = 3, x - y = 1")
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.operation = "limit"  # type: ignore[misc]
    assert isinstance(first.equations, tuple) and isinstance(first.variables, tuple)
    parse_safe_command("integrate a*b wrt b")
    assert parse_safe_command("solve x + y = 3, x - y = 1") == first


_ALLOWED_IMPORTS = {
    "__future__", "dataclasses", "re", "sympy", "types",
    "mathbridge.parser.builder", "mathbridge.parser.limits", "mathbridge.parser.tokenizer", "mathbridge.parser.ode",
}
_FORBIDDEN_CALLS = {
    "eval", "exec", "compile", "__import__", "getattr", "setattr", "delattr", "globals", "locals",
    "vars", "open", "input", "sympify", "parse_expr", "S", "lambdify", "srepr",
}


def test_command_source_has_no_dynamic_evaluation_or_fallback() -> None:
    tree = ast.parse(Path(commands.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
            if name == "compile":
                assert isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "re"
            else:
                assert name not in _FORBIDDEN_CALLS, f"calls {name}() at line {node.lineno}"
        if isinstance(node, ast.Import):
            assert all(alias.name in _ALLOWED_IMPORTS for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert node.module in _ALLOWED_IMPORTS, f"imports from {node.module}"
            assert all(alias.name != "*" for alias in node.names)
        if isinstance(node, ast.Name):
            assert node.id not in {"expression_parser", "matrix_parser", "parse_math_input"}


# ---------------------------------------------------------------------------
# Resource limits: isolated subprocess with timeout and CPU rlimit
# ---------------------------------------------------------------------------

_RUNNER = textwrap.dedent(
    """
    import json, resource, sys, time
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_SECONDS, CPU_SECONDS))
    sys.path.insert(0, REPO_ROOT)
    from mathbridge.parser.commands import parse_safe_command
    results = []
    for text in json.loads(sys.stdin.read()):
        start = time.perf_counter()
        try:
            parse_safe_command(text)
            outcome = "ok"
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
    "solve x = 9^9^9",
    "solve x = 1e999999999",
    "integrate x dx from 0 to 2^abs(10^50)",
    "integrate x dx from ((1+1/7^100)^100)^100 to 1",
    "integrate x^1000000 dx",
    "d/dx (((x^100)^100)^100)",
    "differentiate exp(exp(100.0)) wrt x",
    "limit x as x -> 1e400!",
    "limit x as x -> abs(10^5)!",
    "solve " + ", ".join(["x = 9^9^9"] * 5),
    "solve " + "(" * 40 + "x" + ")" * 40 + " = 1",
    "integrate " + "x " * 120 + "dx",
    "limit x as x -> " + "-" * 400 + "0",
    "solve " + ",".join(["x=1"] * 200),
    "integrate x " + "from 0 to 1 " * 60,
    "d/dx " + "with respect to " * 50,
]


def test_expensive_inputs_are_rejected_quickly_in_isolation() -> None:
    for text, outcome, seconds in _run_isolated(EXPENSIVE):
        assert outcome != "ok" and not outcome.startswith("UNEXPECTED"), (text[:60], outcome)
        assert seconds < 1.0, (text[:60], seconds)


def test_generated_commands_never_crash_or_hang() -> None:
    rng = random.Random(20261216)
    pieces = ["x", "y", "2", "x^2", "sin(x)", "(x+1)", "1/x", "oo", "e", "pi", "max(x, 1)", "9^9^9", "x*y"]
    words = ["from", "to", "wrt", "as", "at", "for", "dx", "dy", "->", "=", ",", "+", "-", "with respect to", ""]
    heads = ["solve", "integrate", "integral of", "differentiate", "d/dx", "d^2/dx^2", "limit", "lim", "diff"]
    texts = []
    for _ in range(600):
        parts = [rng.choice(heads)]
        for _ in range(rng.randint(1, 8)):
            parts.append(rng.choice(pieces if rng.random() < 0.6 else words))
        texts.append(" ".join(p for p in parts if p))
    results = _run_isolated(texts)
    outcomes = {outcome for _, outcome, _ in results}
    assert not any(o.startswith("UNEXPECTED") for o in outcomes), [r for r in results if r[1].startswith("UNEXPECTED")][:5]
    assert max(seconds for _, _, seconds in results) < 1.0
    assert "ok" in outcomes and "MathSyntaxError" in outcomes and "LimitExceededError" in outcomes
