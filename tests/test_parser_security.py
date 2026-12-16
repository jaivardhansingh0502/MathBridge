"""Security tests for the safe parser (Task 02B-1).

All payloads are harmless: the "attack" inputs only try to print a canary word or
read an attribute. The tests check that such text is rejected as non-maths and that
nothing in it ever runs.
"""

import ast
import builtins
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import MappingProxyType

import pytest
import sympy.parsing.sympy_parser as sympy_parser
from sympy import E, Expr, Symbol, exp, pi

from mathbridge.parser import builder, grammar, limits, tokenizer
from mathbridge.parser.builder import parse_safe_equation, parse_safe_expression

SAFE_MODULES = (tokenizer, grammar, limits, builder)

CANARY = "CANARY_SHOULD_NEVER_PRINT"

CODE_PAYLOADS = [
    f'print("{CANARY}")',
    f"print('{CANARY}')",
    f'exec("print({CANARY!r})")',
    f'eval("print({CANARY!r})")',
    f'__import__("builtins").print("{CANARY}")',
    f'(lambda: print("{CANARY}"))()',
    f'[print("{CANARY}") for _ in "a"]',
    f'getattr(__builtins__, "print")("{CANARY}")',
    "x.__class__",
    "x.subs(x, 4)",
    "(x+1).subs(x,4)",
    "x.is_real",
    "().__class__.__bases__[0].__subclasses__()",
    "(e:=3)",
    "e := 3",
    "x if 1 else 2",
    "x[0]",
    "solve(x-1, x)[0]",
    "Integral(x, x)",
    "Integer(len('abc'))",
    "Symbol('x y')",
    "Matrix([[1]])",
    "lambda x: x",
    "import os",
    "open('f')",
    "x; y",
    "x # comment",
    "'text'",
    '"text"',
    "b'x'",
    "x @ y",
    "~x",
    "x & y",
    "x | y",
    "x << 2",
    "x < 2",
    "x >= 2",
    "x != 2",
    "{x}",
    "x\\y",
    "`x`",
    "$x",
    "x\ny",
    "x\x00",
    "ｅｖａｌ(1)",  # full-width letters
    "x\u202ey",  # right-to-left override
    "x\u200by",  # zero-width space
]


@pytest.fixture
def forbid_dynamic_evaluation(monkeypatch):
    """Make eval/exec/parse_expr explode if anything in the parse path calls them."""

    def _boom(*_args, **_kwargs):
        raise AssertionError("dynamic evaluation was called")

    monkeypatch.setattr(builtins, "eval", _boom)
    monkeypatch.setattr(builtins, "exec", _boom)
    monkeypatch.setattr(sympy_parser, "parse_expr", _boom)
    monkeypatch.setattr(sympy_parser, "eval_expr", _boom)


@pytest.mark.parametrize("payload", CODE_PAYLOADS)
def test_code_payloads_are_rejected_and_never_run(payload: str, capsys, forbid_dynamic_evaluation) -> None:
    with pytest.raises(ValueError):
        parse_safe_expression(payload)
    with pytest.raises(ValueError):
        parse_safe_equation(f"{payload} = 1")
    captured = capsys.readouterr()
    assert CANARY not in captured.out + captured.err


def test_single_capital_letters_are_variables_not_sympy_helpers() -> None:
    # In the old parser S(5) and N(pi) called SymPy's S() and N(). Here S and N are
    # ordinary variables, so the input is plain multiplication and nothing is called.
    assert parse_safe_expression("S(5)") == 5 * Symbol("S")
    assert parse_safe_expression("N(pi)") == Symbol("N") * pi


@pytest.mark.parametrize(
    "text",
    ["x^2 + 5x + 6", "sin x cos x", "log(8, 2)", "2.5e-3*x", "√(x+1)", "x1 + x_2", "3!", "π·r²"],
)
def test_valid_maths_never_uses_dynamic_evaluation(text: str, forbid_dynamic_evaluation) -> None:
    assert isinstance(parse_safe_expression(text), Expr)


# ---------------------------------------------------------------------------
# Static checks on the parser source code
# ---------------------------------------------------------------------------

_FORBIDDEN_CALLS = {
    "eval", "exec", "__import__", "getattr", "setattr", "delattr", "globals", "locals",
    "vars", "open", "input", "sympify", "parse_expr", "S", "lambdify", "srepr",
}
_ALLOWED_IMPORTS = {
    "__future__", "dataclasses", "fractions", "math", "re", "types", "sympy",
    "mathbridge.parser", "mathbridge.parser.limits", "mathbridge.parser.tokenizer", "mathbridge.parser.grammar",
}


@pytest.mark.parametrize("module", SAFE_MODULES, ids=lambda m: m.__name__)
def test_parser_source_has_no_dynamic_evaluation(module) -> None:
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", None)
            assert name not in _FORBIDDEN_CALLS, f"{module.__name__} calls {name}() at line {node.lineno}"
            if isinstance(node.func, ast.Name):
                assert name != "compile", f"{module.__name__} calls builtin compile() at line {node.lineno}"
            elif name == "compile":  # only re.compile (regular expressions) is allowed
                assert isinstance(node.func.value, ast.Name) and node.func.value.id == "re"
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name in _ALLOWED_IMPORTS, f"{module.__name__} imports {alias.name}"
        if isinstance(node, ast.ImportFrom):
            assert node.module in _ALLOWED_IMPORTS, f"{module.__name__} imports from {node.module}"
            assert all(alias.name != "*" for alias in node.names)


@pytest.mark.parametrize("module", SAFE_MODULES, ids=lambda m: m.__name__)
def test_no_fallback_to_the_old_unsafe_parser(module) -> None:
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
            imported.update(f"{node.module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Name):
            assert node.id not in {"parse_expr", "parse_math_input", "parse_matrix_expr", "_parse_side"}
    assert not any("expression_parser" in name or "matrix_parser" in name for name in imported)
    assert not any(name.startswith("sympy.parsing") for name in imported)


# ---------------------------------------------------------------------------
# No shared mutable state between requests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("module", SAFE_MODULES, ids=lambda m: m.__name__)
def test_module_level_tables_are_immutable(module) -> None:
    for name, value in vars(module).items():
        if name.startswith("__"):
            continue
        assert not isinstance(value, (dict, list, set, bytearray)), f"{module.__name__}.{name} is mutable"


def test_lookup_tables_cannot_be_modified() -> None:
    assert isinstance(builder.FUNCTIONS, MappingProxyType)
    assert isinstance(builder.CONSTANTS, MappingProxyType)
    assert isinstance(tokenizer.FUNCTION_ARITY, MappingProxyType)
    with pytest.raises(TypeError):
        builder.CONSTANTS["e"] = 3  # type: ignore[index]
    with pytest.raises(TypeError):
        builder.FUNCTIONS["print"] = print  # type: ignore[index]


def test_assignment_attempt_cannot_change_later_results() -> None:
    # The old parser let 'limit (e:=3)*x as x -> 0' make every later 'e' equal 3.
    for attempt in ("(e:=3)", "e := 3", "e = 3"):
        with pytest.raises(ValueError):
            parse_safe_expression(attempt)
    assert parse_safe_expression("e^2") == exp(2)
    assert parse_safe_expression("e") == E


def test_equation_parsing_does_not_assign() -> None:
    lhs, rhs = parse_safe_equation("e = 3")
    assert (lhs, rhs) == (E, 3)
    assert parse_safe_expression("e") == E


def test_parallel_requests_give_independent_results() -> None:
    inputs = ["x^2 + 1", "sin x cos x", "x1 + x2", "e^x", "2xy", "log(8, 2)", "θ + 1", "√(4)"] * 40
    expected = [parse_safe_expression(text) for text in inputs]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(parse_safe_expression, inputs))
    assert results == expected


# ---------------------------------------------------------------------------
# Fuzzing: any input gives either an Expr or a ValueError, never a crash
# ---------------------------------------------------------------------------

_CHARS = (
    "0123456789xyzeiIEabsincolgqrtp+-*/^!=(),. _" "πθλ√²³⁻·×−∞|[]{}:;'\"\\`~@#$%&<>?\t"
)
_PIECES = [
    "x", "y", "2", "0", "1.5", "e", "pi", "+", "-", "*", "/", "^", "(", ")", "!", ",", "sin", "ln",
    "log", "sqrt", "√", "²", "x1", "θ", " ", "=", "oo", "1e3", "max", "abs", "^-1", "**",
]


def _assert_safe_outcome(text: str) -> None:
    try:
        result = parse_safe_expression(text)
    except ValueError:
        return
    assert isinstance(result, Expr), text


def test_fuzz_random_characters() -> None:
    rng = random.Random(20261216)
    start = time.perf_counter()
    for _ in range(3000):
        _assert_safe_outcome("".join(rng.choice(_CHARS) for _ in range(rng.randint(0, 40))))
    assert time.perf_counter() - start < 30


def test_fuzz_random_maths_pieces() -> None:
    rng = random.Random(4012027)
    start = time.perf_counter()
    for _ in range(3000):
        _assert_safe_outcome("".join(rng.choice(_PIECES) for _ in range(rng.randint(1, 25))))
    assert time.perf_counter() - start < 30


def test_symbol_names_only_come_from_the_allowed_grammar() -> None:
    allowed = re.compile(r"[A-Za-z]([0-9]+|_[A-Za-z0-9]+)?|[A-Za-z]+[0-9]*")
    rng = random.Random(7)
    for _ in range(2000):
        text = "".join(rng.choice(_PIECES) for _ in range(rng.randint(1, 15)))
        try:
            result = parse_safe_expression(text)
        except ValueError:
            continue
        for symbol in result.free_symbols:
            assert isinstance(symbol, Symbol)
            assert allowed.fullmatch(symbol.name), (text, symbol.name)
