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
from sympy import Integer, Symbol, cos, diff, exp, integrate, simplify, sin, sqrt

from mathbridge.parser.commands import SafeCommand, parse_safe_command
from mathbridge.parser.limits import DEFAULT_LIMITS, LimitExceededError, ParserLimits
from mathbridge.parser.tokenizer import AmbiguousNotationError, MathSyntaxError

REPO_ROOT = Path(__file__).resolve().parents[1]
x, y, z, w, u, v, t, r, theta = (Symbol(n) for n in ("x", "y", "z", "w", "u", "v", "t", "r", "theta"))


def _multi(expr, *variables) -> SafeCommand:
    return SafeCommand("multi_integrate", expression=expr, variables=variables)


# ---------------------------------------------------------------------------
# Correctness: command words, differentials, 'wrt' lists, written order kept
# ---------------------------------------------------------------------------

CASES = {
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
    # definite multiple integrals come in the next step
    "double integrate x*y dx dy from 0 to 1": (MathSyntaxError, "not supported yet"),
    "integrate x*y from 0 to 1 dx dy": (MathSyntaxError, "not supported yet"),
    "double integrate x*y from x = 0 to 1, y = 0 to 2": (MathSyntaxError, "not supported yet"),
    "integrate x*y wrt x, y from 0 to 1": (MathSyntaxError, "not supported yet"),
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


# Plain 'integrate' with several bound pairs is an attempted definite multiple integral: it gets the
# same "not supported yet" error as 'double integrate ... from ...' (not the single-integral usage hint).
PLAIN_BOUND_LISTS = [
    "integrate x*y from x = 0 to 1, y = 0 to 2",
    "integrate x*y from 0 to 1, 0 to 2",
    "integrate x*y from x = 0 to 1 and y = 0 to 2",
    "integrate x*y from x = 0 to 1 AND y = 0 to 2",
    "integral of x*y*z from x = 0 to 1, y = 0 to 2, z = 0 to 3",
    "INT x*y from x = 0 to y, y = 0 to 1",
    "integrate x*y from x = 0 to 1, y = 0 to 2 dx dy",
    "integrate x*y from x = 0 to 1, y = 0 to 2 wrt x, y",
    "integrate x*y from x = -1 to max(1, 2), y = 0 to 2",
    "integrate x*y from x = 0 to 1,y = 0 to 2",
]


@pytest.mark.parametrize("text", PLAIN_BOUND_LISTS)
def test_plain_command_bound_lists_not_supported_yet(text: str) -> None:
    with pytest.raises(MathSyntaxError) as info:
        parse_safe_command(text)
    assert str(info.value) == "Definite multiple integrals (with 'from ... to ...') are not supported yet"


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
