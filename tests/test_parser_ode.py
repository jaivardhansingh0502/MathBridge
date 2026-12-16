"""Task 02B-2 step 2: tests for safe derivative and ODE parsing (ode.py, partial/ode commands,
token-level grammar entry points).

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
from sympy import Derivative, Float, Function, Integer, Symbol, cos, exp, pi, sin

from mathbridge.parser import commands as commands_module
from mathbridge.parser import grammar as g
from mathbridge.parser import ode as ode_module
from mathbridge.parser.commands import SafeCommand, parse_safe_command
from mathbridge.parser.limits import LimitExceededError, ParserLimits, UndefinedExpressionError
from mathbridge.parser.ode import (
    MAX_INITIAL_CONDITIONS,
    MAX_ODE_ORDER,
    InitialCondition,
    SafeODE,
    looks_like_ode,
    parse_safe_ode,
)
from mathbridge.parser.tokenizer import END, SYMBOL, AmbiguousNotationError, MathSyntaxError, Token, tokenize

REPO_ROOT = Path(__file__).resolve().parents[1]
x, t, a, k = (Symbol(n) for n in ("x", "t", "a", "k"))
Y, U = Function("y"), Function("u")
yx, yt, ux = Y(x), Y(t), U(x)


def D(f, var, n=1):
    return Derivative(f, (var, n))


# ---------------------------------------------------------------------------
# ODE correctness
# ---------------------------------------------------------------------------

ODE_CASES = {
    "y' = y": (D(yx, x), yx, yx, x, 1),
    "y'' + 2y = 0": (D(yx, x, 2) + 2 * yx, Integer(0), yx, x, 2),
    "y''' = 6": (D(yx, x, 3), Integer(6), yx, x, 3),
    "y′ = y": (D(yx, x), yx, yx, x, 1),
    "dy/dx = x*y": (D(yx, x), x * yx, yx, x, 1),
    "dy / dx = sin(x)": (D(yx, x), sin(x), yx, x, 1),
    "d^2y/dx^2 + y = 0": (D(yx, x, 2) + yx, Integer(0), yx, x, 2),
    "d2y/dx2 = -y": (D(yx, x, 2), -yx, yx, x, 2),
    "d^2y/dt^2 = -9.8": (D(yt, t, 2), -Float("9.8"), yt, t, 2),
    "y'(t) = t*y(t)": (D(yt, t), t * yt, yt, t, 1),
    "y' = t*y": (D(yt, t), t * yt, yt, t, 1),
    "y' = a*y": (D(yx, x), a * yx, yx, x, 1),
    "x*y' = y": (x * D(yx, x), yx, yx, x, 1),
    "2y'' - 3y' + y = sin(x)": (2 * D(yx, x, 2) - 3 * D(yx, x) + yx, sin(x), yx, x, 2),
    "u' = -k*u": (D(ux, x), -k * ux, ux, x, 1),
    "y'^2 = y": (D(yx, x) ** 2, yx, yx, x, 1),
    "exp(y) * y' = cos(x)": (exp(yx) * D(yx, x), cos(x), yx, x, 1),
    "y' = y(x)^2 + 1": (D(yx, x), yx**2 + 1, yx, x, 1),
    "(y + 1) y' = 0": ((yx + 1) * D(yx, x), Integer(0), yx, x, 1),
}


@pytest.mark.parametrize("text", list(ODE_CASES))
def test_ode(text: str) -> None:
    lhs, rhs, function, variable, order = ODE_CASES[text]
    assert parse_safe_ode(text) == SafeODE(lhs, rhs, function, variable, order)


def test_initial_conditions() -> None:
    result = parse_safe_ode("y'' + y = 0, y(0) = 1, y'(0) = 0")
    assert result.initial_conditions == (
        InitialCondition(0, Integer(0), Integer(1)),
        InitialCondition(1, Integer(0), Integer(0)),
    )
    result = parse_safe_ode("y' = y; y(pi/2) = a")
    assert result.initial_conditions == (InitialCondition(0, pi / 2, a),)
    result = parse_safe_ode("d^2y/dt^2 = -y, y(0) = 1, y(1) = 2")
    assert [c.point for c in result.initial_conditions] == [Integer(0), Integer(1)]


@pytest.mark.parametrize(
    "text",
    ["solve y' = y", "ode y' = y", "ODE y' = y", "dsolve y' = y", "solve ode y' = y"],
)
def test_ode_commands(text: str) -> None:
    expected = SafeODE(D(yx, x), yx, yx, x, 1)
    assert parse_safe_command(text) == SafeCommand("ode", variables=(x,), order=1, ode=expected)


def test_solve_without_ode_notation_is_still_an_equation() -> None:
    assert parse_safe_command("solve 2x = 4").operation == "solve"


@pytest.mark.parametrize(
    ("text", "expected"),
    [("y' = y", True), ("dy/dx = 1", True), ("d^2y/dx^2 = 1", True), ("x = 1", False),
     ("2y'' = 1", True), ("d/dx x", False), ("solve 2x = 4", False), (None, False)],
)
def test_looks_like_ode(text, expected) -> None:
    assert looks_like_ode(text) is expected


# Compatibility: the old parser gives the same equation, function, order and initial conditions
# on these harmless inputs, so a later migration keeps behaviour.
OLD_COMPATIBLE = [
    "y' = y", "y'' + 2y = 0", "dy/dx = x*y", "d^2y/dx^2 + y = 0", "d2y/dx2 = -y",
    "y' = y, y(0) = 1", "y'' + y = 0, y(0) = 1, y'(0) = 0", "ode y' + y = 0", "solve y' = x",
    "2y'' - 3y' + y = sin(x)", "y'(t) = t*y(t)",
]


@pytest.mark.parametrize("text", OLD_COMPATIBLE)
def test_ode_agrees_with_old_parser(text: str) -> None:
    from mathbridge.parser.expression_parser import parse_math_input

    old = parse_math_input(text)
    new = parse_safe_command(text).ode
    assert old.operation == "ode"
    assert (old.lhs, old.rhs, old.ode_func, old.ode_order) == (new.lhs, new.rhs, new.function, new.order)
    f, var = new.function, new.variable
    new_ics = {
        (f.diff(var, c.order).subs(var, c.point) if c.order else f.subs(var, c.point)): c.value
        for c in new.initial_conditions
    }
    assert (old.ode_ics or {}) == new_ics


# ---------------------------------------------------------------------------
# Partial derivatives (command layer)
# ---------------------------------------------------------------------------

y = Symbol("y")
PARTIAL_CASES = {
    "partial x*y wrt x": (x * y, (x,), 1),
    "partial derivative of x^2*y wrt x, y": (x**2 * y, (x, y), 1),
    "partial differentiation of sin(x*y) wrt y": (sin(x * y), (y,), 1),
    "partial diff x^3 wrt x, x": (x**3, (x, x), 1),
    "partial x^2": (x**2, (x,), 1),
    "∂/∂y x*y^2": (x * y**2, (y,), 1),
    "∂/∂x(x*y)": (x * y, (x,), 1),
    "∂^2/∂x^2 x^3*y": (x**3 * y, (x,), 2),
    "partial ∂/∂y x*y": (x * y, (y,), 1),
}


@pytest.mark.parametrize("text", list(PARTIAL_CASES))
def test_partial(text: str) -> None:
    expr, variables, order = PARTIAL_CASES[text]
    assert parse_safe_command(text) == SafeCommand("partial", expression=expr, variables=variables, order=order)


@pytest.mark.parametrize("text", ["partial x*y wrt x", "partial x^2*y wrt x, y", "∂/∂y x*y^2"])
def test_partial_agrees_with_old_parser(text: str) -> None:
    from mathbridge.parser.expression_parser import parse_math_input

    old, new = parse_math_input(text), parse_safe_command(text)
    assert (old.operation, old.lhs, old.wrt_vars) == ("partial", new.expression, new.variables * new.order)


# ---------------------------------------------------------------------------
# Rejections
# ---------------------------------------------------------------------------

ODE_AMBIGUOUS = [
    "y' = x + t",  # independent variable unclear
    "xy' = 1",  # (xy)' or x*y'?
    "y' + z' = 0",  # two unknown functions
    "y'(0) = y",  # value inside the equation
    "y' = y(x + 1)",  # function of another argument, or multiplication?
    "y' = y(2)",
    "dy/dx = y(t)",  # x and t
    "dx/dx = 1",  # function and variable are the same letter
    "y'(y) = 1",
    "y' = 1, y(x) = 2",  # initial condition contains the variable
    "y' = 1, y(0) = y",
    "y' = √2x",  # parser-level ambiguity still applies
]


@pytest.mark.parametrize("text", ODE_AMBIGUOUS)
def test_ambiguous_odes_are_rejected(text: str) -> None:
    with pytest.raises(AmbiguousNotationError):
        parse_safe_ode(text)


ODE_MALFORMED = [
    "", "  ", "y = 2", "(y)' = 1", "y'", "y' = ", "= y'", "y' = y = 1", "dy = x dx", "2' = 1", "y'' '",
    "e' = 1", "dy/de = 1", "d^2y/dx = 1", "dy/dx^2 = 1", "d^3y/dx^2 = 1", "d^0y/dx^0 = 1", "dy/dxy = 1",
    "y' = y, y(0)", "y' = y, y(0) = ", "y' = y, z(0) = 1", "y' = y, y'(0) = 1", "y' = y, y(0) = 1, y(0) = 2",
    "y' = y, dy/dx(0) = 1", "y' = y, y(0 = 1", "y' = y, y(0)) = 1", "y' = y,", "y' = (y", "y' = y)",
    "y' = y'(0)'", "y' = 'y", "y' = y\n", "y' = y; import os", "y'' = y, y''(0) = 1",
    "ode", "dsolve", "solve ode", "ode x = 1", "solve ode x = 1",
]


@pytest.mark.parametrize("text", ODE_MALFORMED)
def test_malformed_odes_are_rejected(text: str) -> None:
    with pytest.raises(MathSyntaxError):
        parse_safe_command(text if text.split(" ")[0] in {"ode", "dsolve", "solve"} else "ode " + text)


PARTIAL_MALFORMED = [
    "partial", "partial x wrt", "partial x from 0 to 1", "∂/∂ x", "∂x x", "∂/∂x", "∂^2/∂x x",
    "∂/∂e x", "∂/∂x x wrt x", "partial x*y wrt x*y", "∂",
]


@pytest.mark.parametrize("text", PARTIAL_MALFORMED)
def test_malformed_partials_are_rejected(text: str) -> None:
    with pytest.raises(MathSyntaxError):
        parse_safe_command(text)


def test_order_and_count_limits() -> None:
    with pytest.raises(LimitExceededError) as info:
        parse_safe_ode("y" + "'" * (MAX_ODE_ORDER + 1) + " = 0")
    assert info.value.limit_name == "max_ode_order"
    assert parse_safe_ode("y" + "'" * MAX_ODE_ORDER + " = 0").order == MAX_ODE_ORDER
    with pytest.raises(LimitExceededError):
        parse_safe_ode(f"d^{MAX_ODE_ORDER + 1}y/dx^{MAX_ODE_ORDER + 1} = 0")
    with pytest.raises(LimitExceededError) as info:
        parse_safe_ode("y'' = y, " + ", ".join(f"y({i}) = 0" for i in range(MAX_INITIAL_CONDITIONS + 1)))
    assert info.value.limit_name == "max_initial_conditions"
    with pytest.raises(LimitExceededError):
        parse_safe_ode("y'' = y, y" + "'" * 50 + "(0) = 1")
    with pytest.raises(LimitExceededError) as info:
        parse_safe_command("∂^11/∂x^11 x")
    assert info.value.limit_name == "max_derivative_order"
    with pytest.raises(MathSyntaxError):
        parse_safe_ode("d^1000y/dx^1000 = 0")  # more than 3 digits is not Leibniz syntax


# ---------------------------------------------------------------------------
# Security
# ---------------------------------------------------------------------------

PAYLOADS = [
    "y' = __import__('os').system('true')",
    "y' = y.__class__",
    "y' = eval('1')",
    "y' = Function('f')(x)",
    "y' = Derivative(y, x)",
    "y' = y, y(0) = exec('1')",
    "y' = y, y(__import__('os')) = 1",
    "y'' = y, y'(0) = ().__class__",
    "y' = [y][0]",
    "y' = lambda: 1",
    "y' = y`",
    "y' = 'abc'",
    "y\"(0) = 1",
]


@pytest.mark.parametrize("text", PAYLOADS)
def test_code_like_payloads_are_rejected(text: str) -> None:
    with pytest.raises(ValueError):
        parse_safe_ode(text)
    with pytest.raises(ValueError):
        parse_safe_command("ode " + text)


def test_placeholder_names_cannot_be_typed_by_users() -> None:
    # Placeholders contain a prime; the tokenizer never produces such names.
    with pytest.raises(MathSyntaxError):
        tokenize("y'")
    result = parse_safe_ode("y' = y1 + y_1")
    assert {s.name for s in result.rhs.free_symbols} == {"y1", "y_1"}
    assert not any("'" in s.name for e in (result.lhs, result.rhs) for s in e.free_symbols)


def test_non_text_bad_limits_and_str_subclass() -> None:
    for value in (None, 1, b"y' = y"):
        with pytest.raises(MathSyntaxError):
            parse_safe_ode(value)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        parse_safe_ode("y' = y", limits=object())  # type: ignore[arg-type]

    class Sneaky(str):
        def split(self, *args):  # pragma: no cover - must never be called
            raise AssertionError("subclass method used")

        def __getitem__(self, item):  # pragma: no cover
            raise AssertionError("subclass method used")

    assert parse_safe_ode(Sneaky("y' = y")).order == 1


def test_parser_limits_apply_to_every_part() -> None:
    small = ParserLimits(max_exponent=5)
    with pytest.raises(LimitExceededError):
        parse_safe_ode("y' = 2^6", limits=small)
    with pytest.raises(LimitExceededError):
        parse_safe_ode("y' = y, y(0) = 2^6", limits=small)
    with pytest.raises(LimitExceededError):
        parse_safe_ode("y' = " + "y + " * 300 + "1")
    with pytest.raises(LimitExceededError):
        parse_safe_ode("y' = " + "(" * 40 + "y" + ")" * 40)
    with pytest.raises(UndefinedExpressionError):
        parse_safe_ode("y' = y, y(0) = 1/0")


def test_results_are_immutable() -> None:
    result = parse_safe_ode("y' = y, y(0) = 1")
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.order = 5  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.initial_conditions[0].value = 2  # type: ignore[misc]
    assert isinstance(result.initial_conditions, tuple)
    assert parse_safe_ode("u' = u").function == ux
    assert parse_safe_ode("y' = y, y(0) = 1") == result


def test_token_entry_points_validate_their_input() -> None:
    good = tokenize("x + 1")
    assert g.parse_expression_tokens(good) == g.parse_expression_ast("x + 1")
    assert g.parse_equation_tokens(tokenize("x = 1")) == g.parse_equation_ast("x = 1")
    bad_inputs = [
        [*good],  # list, not tuple
        (),
        good[:-1],  # no END
        (Token(END, "", 0), *good),  # END in the middle
        (*good[:-1], ("SYMBOL", "x", 0), good[-1]),  # not a Token
    ]
    for tokens in bad_inputs:
        with pytest.raises(MathSyntaxError):
            g.parse_expression_tokens(tokens)  # type: ignore[arg-type]
    many = tuple(Token(SYMBOL, "x", i) for i in range(301)) + (Token(END, "", 301),)
    with pytest.raises(LimitExceededError):
        g.parse_expression_tokens(many)
    with pytest.raises(TypeError):
        g.parse_expression_tokens(good, limits=None)  # type: ignore[arg-type]


def _tokens(*items) -> tuple[Token, ...]:
    return tuple(Token(kind, text, i) for i, (kind, text) in enumerate(items)) + (Token(END, "", len(items)),)


FORGED_TOKENS = [
    _tokens(("NUMBER", "1e999999999")),  # bypassed the tokenizer's exponent check
    _tokens(("NUMBER", "9" * 51)),  # more than max_number_digits
    _tokens(("NUMBER", "1_000")),
    _tokens(("NUMBER", " 1")),
    _tokens(("FUNCTION", "eval"), ("LPAREN", "("), ("NUMBER", "1"), ("RPAREN", ")")),
    _tokens(("FUNCTION", "__import__"), ("LPAREN", "("), ("NUMBER", "1"), ("RPAREN", ")")),
    _tokens(("SYMBOL", "__class__")),
    _tokens(("SYMBOL", "x.real")),
    _tokens(("SYMBOL", "os")),  # multi-letter non-Greek name
    _tokens(("SYMBOL", "pi")),  # constants and functions are not symbols
    _tokens(("SYMBOL", "sin")),
    _tokens(("SYMBOL", "wrt")),
    _tokens(("SYMBOL", "")),
    _tokens(("SYMBOL", "x" + "'" * 21)),
    _tokens(("CONSTANT", "zoo")),
    _tokens(("CONSTANT", "nan")),
    _tokens(("OPERATOR", "**")),
    _tokens(("OPERATOR", "%")),
    _tokens(("OPERATOR", ".")),
    _tokens(("ROOT", "exp"), ("SYMBOL", "x")),
    _tokens(("LPAREN", "["), ("SYMBOL", "x"), ("RPAREN", "]")),
    _tokens(("ATTRIBUTE", "x")),
    _tokens(("END", "x")),
]


@pytest.mark.parametrize("tokens", FORGED_TOKENS, ids=range(len(FORGED_TOKENS)))
def test_forged_tokens_cannot_bypass_tokenizer_rules(tokens) -> None:
    with pytest.raises(ValueError):
        g.parse_expression_tokens(tokens)


def test_forged_token_objects_are_rejected() -> None:
    class SneakyText(str):
        def __eq__(self, other):  # pragma: no cover - must never be trusted
            return True

        __hash__ = str.__hash__

    for token in (
        Token(SYMBOL, SneakyText("x"), 0),
        Token(SYMBOL, "x", -1),
        Token(SYMBOL, "x", 1.5),  # type: ignore[arg-type]
        Token(SYMBOL, "x", None),  # type: ignore[arg-type]
        Token(SneakyText("SYMBOL"), "x", 0),
    ):
        with pytest.raises(MathSyntaxError):
            g.parse_expression_tokens((token, Token(END, "", 1)))


def test_valid_hand_built_tokens_match_the_tokenizer() -> None:
    for text in ["x1 + alpha_2*theta", "sqrt(2)^3 - e*pi", "√x + max(x, 1)!", "2.5e3/y"]:
        rebuilt = tuple(Token(t.kind, t.text, t.position) for t in tokenize(text))
        assert g.parse_expression_tokens(rebuilt) == g.parse_expression_ast(text)
    assert g.parse_expression_tokens(_tokens(("SYMBOL", "y''"))) == g.Symbol("y''")  # ODE placeholder


def test_random_token_sequences_never_crash() -> None:
    rng = random.Random(20261218)
    vocabulary = [
        ("NUMBER", "2"), ("NUMBER", "1.5"), ("NUMBER", "1e400"), ("SYMBOL", "x"), ("SYMBOL", "y'"),
        ("CONSTANT", "pi"), ("CONSTANT", "oo"), ("FUNCTION", "sin"), ("FUNCTION", "max"), ("ROOT", "sqrt"),
        ("OPERATOR", "+"), ("OPERATOR", "^"), ("OPERATOR", "!"), ("OPERATOR", "="), ("OPERATOR", ","),
        ("OPERATOR", "/"), ("OPERATOR", "-"), ("LPAREN", "("), ("RPAREN", ")"),
    ]
    from mathbridge.parser.builder import build
    from mathbridge.parser.limits import check_constant_sizes

    for _ in range(2000):
        tokens = _tokens(*(rng.choice(vocabulary) for _ in range(rng.randint(1, 12))))
        try:
            node = g.parse_expression_tokens(tokens)
            check_constant_sizes(node)
            build(node)
        except ValueError:
            pass


def test_initial_conditions_must_be_consistent() -> None:
    with pytest.raises(MathSyntaxError):
        parse_safe_ode("y'' = y, y(0.5) = 1, y(1/2) = 2")  # same point written twice
    with pytest.raises(MathSyntaxError):
        parse_safe_ode("y'' = y, y'(2) = 1, y'(4/2) = 1")
    for text in ["y' = y, y(t) = 1", "y' = y, y(0) = x", "y' = a*y, y(0) = t"]:
        with pytest.raises(AmbiguousNotationError):  # variable only inferred: x / t would be unclear
            parse_safe_ode(text)
    for text in ["y' = y, y(oo) = 1", "y' = y, y(0) = -oo", "y' = y, y(0) = oo*I"]:
        with pytest.raises(MathSyntaxError):
            parse_safe_ode(text)
    # Stated variable: other letters are parameters
    assert parse_safe_ode("y'(t) = y, y(a) = b").initial_conditions[0].point == Symbol("a")
    assert parse_safe_ode("dy/dt = y, y(x) = 1").initial_conditions[0].point == x
    assert parse_safe_ode("y'' = y, y(0) = 1, y(1) = 1").order == 2


@pytest.mark.parametrize("module", [commands_module, ode_module], ids=lambda m: m.__name__)
def test_module_level_tables_are_immutable(module) -> None:
    for name, value in vars(module).items():
        if not name.startswith("__"):
            assert not isinstance(value, (dict, list, set, bytearray)), f"{module.__name__}.{name} is mutable"


_ALLOWED_IMPORTS = {
    "__future__", "dataclasses", "re", "sympy", "mathbridge.parser",
    "mathbridge.parser.builder", "mathbridge.parser.limits", "mathbridge.parser.tokenizer",
}
_FORBIDDEN_CALLS = {
    "eval", "exec", "compile", "__import__", "getattr", "setattr", "delattr", "globals", "locals",
    "vars", "open", "input", "sympify", "parse_expr", "S", "lambdify", "srepr", "subs",
}


def test_ode_source_has_no_dynamic_evaluation_or_fallback() -> None:
    tree = ast.parse(Path(ode_module.__file__).read_text(encoding="utf-8"))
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
            if node.module == "mathbridge.parser":
                assert {alias.name for alias in node.names} <= {"grammar"}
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
        pytest.fail(f"ODE parser did not finish within {timeout}s")
    assert completed.returncode == 0, completed.stderr[-2000:]
    return json.loads(completed.stdout)


EXPENSIVE = [
    "ode y' = 9^9^9",
    "ode y' = 1e999999999",
    "ode y' = y^(10^50)",
    "ode y' = (((y^100)^100)^100)",
    "ode y' = y, y(0) = abs(10^5)!",
    "ode y' = y, y(((1+1/7^100)^100)^100) = 1",
    "ode y' = exp(exp(100.0))*y",
    "ode " + "y'" * 150 + " = 0",
    "ode y" + "'" * 900 + " = 0",
    "ode y' = y" + ", y(0) = 1" * 90,
    "ode y' = " + "sin(" * 40 + "y" + ")" * 40,
    "ode " + "d^2y/dx^2 + " * 90 + "y = 0",  # over max_input_length
    "∂/∂x " + "(" * 400 + "x" + ")" * 400,
    "partial x wrt " + ", ".join(["x"] * 400),
]


def test_expensive_inputs_are_rejected_quickly_in_isolation() -> None:
    for text, outcome, seconds in _run_isolated(EXPENSIVE):
        assert outcome != "ok" and not outcome.startswith("UNEXPECTED"), (text[:60], outcome)
        assert seconds < 1.0, (text[:60], seconds)


def test_generated_odes_never_crash_or_hang() -> None:
    rng = random.Random(20261217)
    pieces = ["y", "y'", "y''", "y'''", "dy/dx", "d^2y/dx^2", "d2y/dt2", "y(x)", "y'(t)", "x", "t", "2",
              "sin(y)", "exp(x)", "9^9^9", "(y+1)", "u'", "e", "y(0)", "x*y'", "xy'", "y′"]
    joiners = [" + ", " - ", " * ", " = ", " ", "^2 ", ", ", ", y(0) = 1, ", "/", " = 0, y'(0) = ", ""]
    texts = []
    for _ in range(600):
        parts = [rng.choice(["ode ", "solve ", "dsolve ", ""])]
        for _ in range(rng.randint(1, 7)):
            parts.append(rng.choice(pieces))
            parts.append(rng.choice(joiners))
        text = "".join(parts)
        texts.append(text if text.split(" ")[0] in {"ode", "solve", "dsolve"} else "ode " + text)
    results = _run_isolated(texts)
    outcomes = {outcome for _, outcome, _ in results}
    assert not any(o.startswith("UNEXPECTED") for o in outcomes), [r for r in results if r[1].startswith("UNEXPECTED")][:5]
    assert max(seconds for _, _, seconds in results) < 1.0
    assert {"ok", "MathSyntaxError", "AmbiguousNotationError", "LimitExceededError"} <= outcomes
