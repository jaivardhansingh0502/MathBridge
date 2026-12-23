"""Tests for the standalone safe LaTeX wrapper (mathbridge/parser/latex.py), Task 02B-2 step 4.

Expected values are worked out by hand, not produced by the code under test.
"""

from __future__ import annotations

import ast
import builtins
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from sympy import Abs, Derivative, Function, ImmutableMatrix, Rational, Symbol, cos, exp, log, oo, pi, sin, sqrt
from sympy.parsing import sympy_parser

from mathbridge.parser import latex as latex_module
from mathbridge.parser.latex import (
    MAX_LATEX_COMMANDS,
    MAX_LATEX_DEPTH,
    MAX_LATEX_LENGTH,
    SafeLatexResult,
    parse_safe_latex,
)
from mathbridge.parser.limits import LimitExceededError, ParserLimits
from mathbridge.parser.tokenizer import AmbiguousNotationError, MathSyntaxError
from mathbridge.recognition import latex_translator

REPO_ROOT = Path(__file__).resolve().parents[1]
x, y, z = Symbol("x"), Symbol("y"), Symbol("z")


# ---------------------------------------------------------------------------
# Expressions and equations
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "latex, expected",
    [
        (r"\frac{x^{2} - 1}{x - 1}", (x**2 - 1) / (x - 1)),
        (r"\sqrt{16} + 3^{2}", 13),
        (r"\sqrt[3]{27}", 3),
        (r"\left(x + 2\right)^{2}", (x + 2) ** 2),
        (r"\log_{2}(8)", 3),
        (r"\log_{10}(x)", log(x, 10)),
        (r"\log_2 8", 3),
        (r"x^2 y", x**2 * y),  # LaTeX: ^ takes one token, so x^2 y is x²·y
        (r"x^{2}y", x**2 * y),
        (r"x^2y", x**2 * y),  # LaTeX: x²·y
        (r"e^\pi", exp(pi)),
        (r"2 \cdot 3 \times 4 \div 6", 4),
        (r"\sin^{2} x + \cos^{2} x", sin(x) ** 2 + cos(x) ** 2),
        (r"\frac{1}{2} x", x / 2),
        (r"|x - 2|", Abs(x - 2)),
        (r"\lvert x \rvert", Abs(x)),
        (r"\lambda + \theta", Symbol("lamda") + Symbol("theta")),
        (r"\pi r^{2}", pi * Symbol("r") ** 2),
        (r"$x + 1$", x + 1),
        (r"$$x + 1$$", x + 1),
        (r"\[x + 1\]", x + 1),
        (r"\(x + 1\)", x + 1),
        (r"\displaystyle x \, + \; 1", x + 1),
        (r"\dfrac{1}{x} + \tfrac{1}{y}", 1 / x + 1 / y),
        (r"e^{x}", exp(x)),
        (r"x_1 + x_2", Symbol("x_1") + Symbol("x_2")),
        (r"3!", 6),
    ],
)
def test_expressions(latex: str, expected) -> None:
    if expected is None:
        with pytest.raises(ValueError):
            parse_safe_latex(latex)
        return
    result = parse_safe_latex(latex)
    assert result.kind == "expression"
    assert result.value == expected


@pytest.mark.parametrize(
    "latex, lhs, rhs",
    [
        (r"x^{2} + 5x + 6 = 0", x**2 + 5 * x + 6, 0),
        (r"|x - 2| = 3", Abs(x - 2), 3),
        (r"\frac{x}{2} = 4", x / 2, 4),
        (r"\sqrt{x} = 3", sqrt(x), 3),
    ],
)
def test_equations(latex: str, lhs, rhs) -> None:
    result = parse_safe_latex(latex)
    assert result.kind == "equation" and result.value == (lhs, rhs)


# ---------------------------------------------------------------------------
# Commands: integrals, limits, derivatives (bounds, variables and order are kept)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "latex, operation, expression, variables, extra",
    [
        (r"\int x \cos(x) \, dx", "integrate", x * cos(x), (x,), {"bounds": None}),
        (r"\int_{0}^{\pi} \sin(x) \, dx", "integrate", sin(x), (x,), {"bounds": (0, pi)}),
        (r"\int_{0}^{2} x^{2} \, dx", "integrate", x**2, (x,), {"bounds": (0, 2)}),
        (r"\int_0^1 x^2 dx", "integrate", x**2, (x,), {"bounds": (0, 1)}),
        (r"\int_{-1}^{1} y^{3} \, dy", "integrate", y**3, (y,), {"bounds": (-1, 1)}),
        (r"\int \sin x \, \mathrm{d}x", "integrate", sin(x), (x,), {"bounds": None}),
        (r"\int x^{2}", "integrate", x**2, (x,), {"bounds": None}),
        (r"\lim_{x \to 0} \frac{\sin(x)}{x}", "limit", sin(x) / x, (x,), {"point": 0, "direction": "+-"}),
        (r"\lim_{x \to 0^{+}} \frac{1}{x}", "limit", 1 / x, (x,), {"point": 0, "direction": "+"}),
        (r"\lim_{x\to 0^-} \frac{1}{x}", "limit", 1 / x, (x,), {"point": 0, "direction": "-"}),
        (r"\lim_{x \to \infty} \frac{1}{x}", "limit", 1 / x, (x,), {"point": oo}),
        (r"\lim_{t \rightarrow 2} t^{2}", "limit", Symbol("t") ** 2, (Symbol("t"),), {"point": 2}),
        (r"\frac{d}{dx} \left( x^{3} \sin(x) \right)", "diff", x**3 * sin(x), (x,), {"order": 1}),
        (r"\frac{d^{2}}{dx^{2}}(x^{4})", "diff", x**4, (x,), {"order": 2}),
        (r"\frac{d^2}{dx^2} x^3", "diff", x**3, (x,), {"order": 2}),
        (r"\frac{\partial}{\partial x} (x^{2} y + y^{3})", "partial", x**2 * y + y**3, (x,), {}),
        (r"\frac{\partial^{2}}{\partial x \partial y} (x^{2} y)", "partial", x**2 * y, (y, x), {}),
        (r"\frac{\partial^{2}}{\partial x^{2}} (x^{3} y)", "partial", x**3 * y, (x, x), {}),
    ],
)
def test_commands(latex: str, operation: str, expression, variables, extra: dict) -> None:
    result = parse_safe_latex(latex)
    assert result.kind == "command"
    command = result.value
    assert (command.operation, command.expression, command.variables) == (operation, expression, variables)
    for field, value in extra.items():
        assert getattr(command, field) == value, field


# ---------------------------------------------------------------------------
# ODEs and matrices
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "latex, order, conditions",
    [
        (r"y'' + y = 0, y(0) = 1, y'(0) = 0", 2, 2),
        (r"\frac{dy}{dx} + 2y = 0, y(0) = 3", 1, 1),
        (r"\frac{d^{2}y}{dx^{2}} + y = 0", 2, 0),
        (r"\frac{d^2y}{dx^2} = -y", 2, 0),
    ],
)
def test_odes(latex: str, order: int, conditions: int) -> None:
    result = parse_safe_latex(latex)
    assert result.kind == "ode"
    ode = result.value
    assert ode.order == order and len(ode.initial_conditions) == conditions
    f = Function("y")(x)
    assert (ode.lhs - ode.rhs).has(Derivative(f, (x, order)))
    assert ode.function == f and ode.variable == x


@pytest.mark.parametrize(
    "latex, operation, matrix",
    [
        (r"$\det \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}$", "det", [[1, 2], [3, 4]]),
        (r"\begin{vmatrix} 5 & 2 \\ 1 & 4 \end{vmatrix}", "det", [[5, 2], [1, 4]]),
        (r"\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}", "inspect", [[1, 2], [3, 4]]),
        (r"\begin{bmatrix} 1 & 2 \\ 3 & 4 \\ \end{bmatrix}", "inspect", [[1, 2], [3, 4]]),
        (r"\begin{matrix} \frac{1}{2} & x \\ \sqrt{4} & 0 \end{matrix}", "inspect", [[Rational(1, 2), x], [2, 0]]),
        (r"\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}^T", "transpose", [[1, 2], [3, 4]]),
        (r"\begin{pmatrix} 1 & 1 \\ 0 & 1 \end{pmatrix}^{3}", "arithmetic", [[1, 3], [0, 1]]),
        (r"2 \cdot \begin{pmatrix} 1 & 2 \end{pmatrix}", "arithmetic", [[2, 4]]),
    ],
)
def test_matrices(latex: str, operation: str, matrix) -> None:
    result = parse_safe_latex(latex)
    assert result.kind == "matrix"
    assert result.value.operation == operation and result.value.matrix == ImmutableMatrix(matrix)


def test_matrix_linear_system() -> None:
    latex = r"\begin{pmatrix} 2 & 1 \\ 1 & 3 \end{pmatrix} x = \begin{pmatrix} 5 \\ 5 \end{pmatrix}"
    command = parse_safe_latex(latex).value
    assert command.operation == "solve_linear" and command.variable == x
    assert command.matrix == ImmutableMatrix([[2, 1], [1, 3]]) and command.rhs == ImmutableMatrix([[5], [5]])


# ---------------------------------------------------------------------------
# Compatibility with the existing translator tests
# ---------------------------------------------------------------------------

_TRANSLATOR_TEST_INPUTS = [
    r"x^{2} + 5x + 6 = 0", r"\frac{x^{2} - 1}{x - 1}", r"\sqrt{16} + 3^{2}", r"\sqrt[3]{27}",
    r"\left(x + 2\right)^{2}", r"\int x \cos(x) \, dx", r"\int_{0}^{\pi} \sin(x) \, dx", r"\int_{0}^{2} x^{2} \, dx",
    r"\frac{d}{dx} \left( x^{3} \sin(x) \right)", r"\frac{\partial}{\partial x} (x^{2} y + y^{3})",
    r"\frac{\partial^{2}}{\partial x \partial y} (x^{2} y)", r"\frac{\partial^{2}}{\partial x^{2}} (x^{3} y)",
    r"\lim_{x \to 0} \frac{\sin(x)}{x}", r"\lim_{x \to 0^{+}} \frac{1}{x}",
    r"$\det \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}$", r"\begin{vmatrix} 5 & 2 \\ 1 & 4 \end{vmatrix}",
    r"y'' + y = 0, y(0) = 1, y'(0) = 0", r"\frac{dy}{dx} + 2y = 0, y(0) = 3", r"\frac{d^{2}y}{dx^{2}} + y = 0",
    r"\frac{d^{2}}{dx^{2}}(x^{4})", r"\log_{2}(8)", r"\log_{10}(x)", r"|x - 2| = 3",
]
# Multiple integrals (step 4B-3); more in test_parser_latex_multi_integral.py.
_TRANSLATOR_TEST_MULTIPLE = [
    r"\iint x y \, dx \, dy",
    r"\int_{0}^{1} \int_{0}^{y} x y \, dx \, dy",
    r"\int_{0}^{1} \int_{0}^{1-x} \int_{0}^{1-x-y} x y z \, dz \, dy \, dx",
]


@pytest.mark.parametrize("latex", _TRANSLATOR_TEST_INPUTS)
def test_translator_test_inputs_are_accepted(latex: str) -> None:
    assert isinstance(parse_safe_latex(latex), SafeLatexResult)


@pytest.mark.parametrize(
    "latex, expression, variables, bounds",
    [
        (_TRANSLATOR_TEST_MULTIPLE[0], x * y, (x, y), ()),
        (_TRANSLATOR_TEST_MULTIPLE[1], x * y, (x, y), ((0, y), (0, 1))),
        (_TRANSLATOR_TEST_MULTIPLE[2], x * y * z, (z, y, x), ((0, 1 - x - y), (0, 1 - x), (0, 1))),
    ],
)
def test_multiple_integrals_are_parsed_exactly(latex: str, expression, variables, bounds) -> None:
    command = parse_safe_latex(latex).value
    assert command.operation == "multi_integrate" and command.expression == expression
    assert command.variables == variables and command.multi_bounds == bounds


@pytest.mark.parametrize("latex", ["", "   ", "$$   $$", r"\frac{1}{2", r"\sqrt[3{x}", r"\unknownfoo{x}"])
def test_translator_invalid_inputs_are_rejected(latex: str) -> None:
    with pytest.raises(ValueError):
        parse_safe_latex(latex)


def test_translator_is_reused_unchanged() -> None:
    # the wrapper calls the existing translator; braced superscripts are LaTeX-equivalent
    assert latex_translator.latex_to_mathbridge(r"\int_{0}^{\pi} \sin(x) \, dx") == "integrate sin(x) from 0 to pi wrt x"
    assert parse_safe_latex(r"\int_{0}^{\pi} \sin(x) \, dx").translated == "integrate sin(x) from 0 to pi wrt x"
    assert parse_safe_latex(r"x^2").translated == "x^(2)"


# ---------------------------------------------------------------------------
# Rejections: meaning would be lost or changed, ambiguous, unsupported, malformed
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "latex, error, message",
    [
        (r"\int_0 x dx", MathSyntaxError, "both bounds"),
        (r"\int^{1} x dx", MathSyntaxError, "both bounds"),
        (r"\int_{0}_{1} x dx", MathSyntaxError, "both bounds"),
        (r"\lim_{x\to0}^{2} x", MathSyntaxError, "superscript"),
        (r"\lim x", MathSyntaxError, "target"),
        (r"\lim_{x \to 0} \lim_{y \to 0} x y", MathSyntaxError, "one"),
        (r"\frac{d^2}{dx} x", MathSyntaxError, "Malformed derivative"),
        (r"\frac{d}{dx^{2}} x", MathSyntaxError, "Malformed derivative"),
        (r"\frac{d}{2}", MathSyntaxError, "Malformed derivative"),
        (r"\frac{d^{11}}{dx^{11}} x", LimitExceededError, "order"),
        (r"x + \frac{d}{dx} x^2", MathSyntaxError, "start"),
        (r"\frac{\partial^{2}}{\partial x} x^2 y", MathSyntaxError, "order"),
        (r"x + \frac{\partial}{\partial x} x", MathSyntaxError, "partial"),
        (r"\partial x", MathSyntaxError, "partial"),
        (r"x^10", AmbiguousNotationError, "braces"),
        (r"x^1.5", AmbiguousNotationError, "braces"),
        (r"e^xy", AmbiguousNotationError, "braces"),
        (r"e^x2", AmbiguousNotationError, "braces"),
        (r"x_1y", AmbiguousNotationError, "braces"),
        (r"\int_0^10 x dx", AmbiguousNotationError, "braces"),
        (r"\int_10^{20} x dx", AmbiguousNotationError, "braces"),
        (r"x_10", AmbiguousNotationError, "braces"),
        (r"\log_10 x", AmbiguousNotationError, "braces"),
        (r"x^-1", AmbiguousNotationError, "braces"),
        (r"x^(2)", AmbiguousNotationError, "braces"),
        (r"e^\frac{1}{2}", AmbiguousNotationError, "braces"),
        (r"x^", MathSyntaxError, "needs"),
        (r"\text{solve} x", MathSyntaxError, r"\\text"),
        (r"\operatorname{eval}(x)", MathSyntaxError, "operatorname"),
        (r"\mathrm{sin}(x)", MathSyntaxError, "one letter"),
        (r"\begin{cases} x \end{cases}", MathSyntaxError, "environment"),
        (r"\begin{array}{cc} 1 & 2 \end{array}", MathSyntaxError, "environment"),
        (r"\begin{pmatrix} \begin{pmatrix} 1 \end{pmatrix} \end{pmatrix}", MathSyntaxError, "Nested"),
        (r"\begin{pmatrix} 1 \end{bmatrix}", MathSyntaxError, "does not match"),
        (r"\begin{pmatrix} 1 & 2", MathSyntaxError, "Missing"),
        (r"1 & 2", MathSyntaxError, "matrix"),
        (r"a \\ b", MathSyntaxError, "matrix"),
        (r"\{x\}", MathSyntaxError, "Unsupported"),
        (r"x \% 2", MathSyntaxError, "Unsupported"),
        (r"\pm 2", MathSyntaxError, "Unsupported"),
        (r"\iint x", MathSyntaxError, "2 integrals need exactly 2 differentials"),
        (r"\varepsilon", MathSyntaxError, "Unsupported"),
        (r"x < 2", MathSyntaxError, "character"),
        (r"x \leq 2", MathSyntaxError, "Unsupported"),
        ("x ≤ 2", MathSyntaxError, "character"),
        ("x$ + $y", MathSyntaxError, "character"),
        (r"\frac{1}{2", MathSyntaxError, "Unbalanced"),
        (r"x}", MathSyntaxError, "Unmatched"),
        (r"(x", MathSyntaxError, "Unbalanced"),
        (r"\frac12", MathSyntaxError, r"\\frac"),
        (r"\sqrt 2", MathSyntaxError, r"\\sqrt"),
        (r"x \to 2", MathSyntaxError, r"\\to"),
        (r"\int xdx", AmbiguousNotationError, "variables"),
        (r"\frac{dy}{dx}", MathSyntaxError, "needs '='"),
        (r"\begin{pmatrix} 1 & & 2 \end{pmatrix}", MathSyntaxError, "Empty"),
        (r"\begin{pmatrix} 1 & 2 \\ 3 \end{pmatrix}", ValueError, "same number"),
        (r"\begin{pmatrix} 1 \end{pmatrix} + 5", ValueError, "scalar"),
    ],
)
def test_rejections(latex: str, error: type, message: str) -> None:
    with pytest.raises(error, match=message):
        parse_safe_latex(latex)


def test_non_text_input() -> None:
    for value in (None, 5, b"x", ["x"]):
        with pytest.raises(MathSyntaxError):
            parse_safe_latex(value)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Resource limits
# ---------------------------------------------------------------------------

def test_raw_length_limit() -> None:
    assert parse_safe_latex("x" + " " * (MAX_LATEX_LENGTH - 1)).value == x
    with pytest.raises(LimitExceededError) as info:
        parse_safe_latex("x" + " " * MAX_LATEX_LENGTH)
    assert info.value.limit_name == "max_latex_length"


def test_translated_length_limit() -> None:
    text = "+".join(["x"] * 600)  # 1199 characters: fine as LaTeX, too long once translated
    with pytest.raises(LimitExceededError) as info:
        parse_safe_latex(text)
    assert info.value.limit_name == "max_input_length"
    with pytest.raises(LimitExceededError):
        parse_safe_latex(r"x + 1", ParserLimits(max_input_length=3))


def test_nesting_limit() -> None:
    assert parse_safe_latex("{" * MAX_LATEX_DEPTH + "x" + "}" * MAX_LATEX_DEPTH).value == x
    for opening, closing in (("{", "}"), ("(", ")"), ("[", "]"), ("{(", ")}")):
        deep = opening * (MAX_LATEX_DEPTH + 1) + "x" + closing * (MAX_LATEX_DEPTH + 1)
        with pytest.raises(LimitExceededError) as info:
            parse_safe_latex(deep)
        assert info.value.limit_name == "max_latex_depth"


def test_command_limit() -> None:
    assert parse_safe_latex(r"\pi" + r" \cdot \pi" * ((MAX_LATEX_COMMANDS - 1) // 2)).kind == "expression"
    with pytest.raises(LimitExceededError) as info:
        parse_safe_latex(r"\, " * (MAX_LATEX_COMMANDS + 1) + r"\pi" * (MAX_LATEX_COMMANDS + 1))
    assert info.value.limit_name == "max_latex_commands"


def test_parser_limits_apply_after_translation() -> None:
    with pytest.raises(LimitExceededError):
        parse_safe_latex(r"9^{9^{9}}")
    with pytest.raises(LimitExceededError):
        parse_safe_latex(r"\begin{pmatrix} 10^{100} & 1 \\ 1 & 10^{100} \end{pmatrix}^{10}")
    with pytest.raises(TypeError):
        parse_safe_latex("x", limits="fast")  # type: ignore[arg-type]


_RUNNER = textwrap.dedent(
    """
    import json, resource, sys, time
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_SECONDS, CPU_SECONDS))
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


def _nested(depth: int) -> str:
    text = "x"
    for level in range(depth):
        text = rf"\frac{{{text}}}{{2}}" if level % 2 else rf"\sqrt{{{text}}}"
    return text


_HEAVY = [
    _nested(10),  # 20 levels of braces, alternating \frac and \sqrt
    _nested(11),  # over the depth limit
    r"\sqrt{x}" * 99,
    r"\frac{1}{x}+" * 99 + "1",
    r"\lvert x " * 99,
    "|x|" * 600,
    r"\int x " + "d x " * 400,
    r"\int x" + r" \, dx" * 95,
    r"\log_{2}" * 99 + "x",
    "x^{" * 20 + "2" + "}" * 20,
    "(" * 20 + "x" + ")" * 20 + "+x" * 900,
    "\\" * 1999,
    r"\begin{pmatrix}" + " & ".join(["1"] * 8) + r"\\" * 50 + r"\end{pmatrix}",
    r"\begin{pmatrix}" + (" & ".join(["x"] * 8) + r" \\ ") * 8 + r"\end{pmatrix}",
    "a" * 2000,
    r"\lim_{x \to " + "0+" * 500 + "} x",
    r"\frac{d}{dx}" * 99,
]


def test_heavy_inputs_finish_quickly_in_isolation() -> None:
    timeout = 60
    code = _RUNNER.replace("CPU_SECONDS", str(timeout)).replace("REPO_ROOT", repr(str(REPO_ROOT)))
    try:
        completed = subprocess.run(
            [sys.executable, "-I", "-c", code], input=json.dumps(_HEAVY), capture_output=True,
            text=True, timeout=timeout, check=False,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("LaTeX wrapper did not finish in time")
    assert completed.returncode == 0, completed.stderr[-2000:]
    for text, outcome, seconds in json.loads(completed.stdout):
        assert not outcome.startswith("UNEXPECTED"), (text, outcome)
        assert seconds < 2.0, (text, seconds)


# ---------------------------------------------------------------------------
# Security
# ---------------------------------------------------------------------------

CANARY = "LATEX_PAYLOAD_RAN"
_PAYLOADS = [
    f"__import__('builtins').print({CANARY!r})",
    rf"\text{{__import__('os').system('echo {CANARY}')}}",
    rf"\operatorname{{eval}}(print({CANARY!r}))",
    rf"\mathrm{{exec}}('print({CANARY!r})')",
    rf"\frac{{eval('print({CANARY!r})')}}{{1}}",
    r"\int (lambda: 1)() dx",
    r"x.__class__",
    r"\sqrt{().__class__.__bases__}",
    r"\begin{pmatrix} __import__('os') & 1 \end{pmatrix}",
    r"\input{/etc/passwd}",
    r"\include{secret}",
    r"\write18{ls}",
    r"\def\x{1} \x",
    r"\newcommand{\y}{2} \y",
    r"\catcode`\^=11",
    r"\csname eval\endcsname",
    r"\verb|x|",
    "Matrix([[1]])",
    "x; import os",
    "x # comment",
    "x\x00",
    "x‮",
    r"\lim_{x \to __import__('os')} x",
    r"\int_{0}^{exec('1')} x dx",
]


@pytest.fixture
def forbid_dynamic_evaluation(monkeypatch):
    def _boom(*args, **kwargs):
        raise AssertionError("dynamic evaluation was called")

    monkeypatch.setattr(builtins, "eval", _boom)
    monkeypatch.setattr(builtins, "exec", _boom)
    monkeypatch.setattr(sympy_parser, "parse_expr", _boom)
    monkeypatch.setattr(sympy_parser, "eval_expr", _boom)


@pytest.mark.parametrize("payload", _PAYLOADS)
def test_code_payloads_are_rejected_and_never_run(payload: str, capsys, forbid_dynamic_evaluation) -> None:
    with pytest.raises(ValueError):
        parse_safe_latex(payload)
    assert CANARY not in capsys.readouterr().out


@pytest.mark.parametrize("latex", _TRANSLATOR_TEST_INPUTS)
def test_valid_input_never_uses_dynamic_evaluation(latex: str, forbid_dynamic_evaluation) -> None:
    parse_safe_latex(latex)


_FORBIDDEN_CALLS = {
    "eval", "exec", "__import__", "getattr", "setattr", "delattr", "globals", "locals", "vars", "open",
    "input", "sympify", "parse_expr", "S", "lambdify", "srepr", "compile",
}


def _calls_and_imports(path: Path) -> tuple[set[str], set[str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    calls, imports = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "compile":
                assert isinstance(node.func.value, ast.Name) and node.func.value.id == "re"
                continue
            calls.add(node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", ""))
        elif isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert all(alias.name != "*" for alias in node.names)
            imports.add(node.module)
    return calls, imports


def test_translator_source_is_pure_string_processing() -> None:
    # the reused translator: only `re`, no dynamic evaluation, no SymPy, no old parser
    calls, imports = _calls_and_imports(Path(latex_translator.__file__))
    assert imports == {"re"}
    assert not calls & _FORBIDDEN_CALLS


def test_wrapper_source_has_no_dynamic_evaluation_or_old_parser() -> None:
    calls, imports = _calls_and_imports(Path(latex_module.__file__))
    assert not calls & _FORBIDDEN_CALLS
    assert imports <= {
        "__future__", "re", "dataclasses", "sympy", "mathbridge.parser.builder", "mathbridge.parser.commands",
        "mathbridge.parser.limits", "mathbridge.parser.matrices", "mathbridge.parser.ode",
        "mathbridge.parser.tokenizer", "mathbridge.recognition.latex_translator",
    }


def test_results_are_immutable_and_independent() -> None:
    first = parse_safe_latex(r"\frac{1}{x}")
    with pytest.raises(Exception):
        first.kind = "command"  # type: ignore[misc]
    with pytest.raises(ValueError):
        parse_safe_latex(r"\frac{1}{x")
    assert parse_safe_latex(r"\frac{1}{x}") == first


def test_module_constants_are_immutable() -> None:
    import re

    for name in dir(latex_module):
        if name.lstrip("_").isupper():
            value = getattr(latex_module, name)
            assert isinstance(value, (int, str, frozenset, tuple, re.Pattern, ParserLimits)), name


def test_random_inputs_only_raise_value_errors() -> None:
    import random

    rng = random.Random(20261216)
    pieces = list("xy012 +-*/=(){}[]^_,|'&") + [
        r"\frac", r"\sqrt", r"\int", r"\lim", r"\to", r"\partial", r"\begin{pmatrix}", r"\end{pmatrix}",
        r"\\", r"\sin", r"\pi", r"\left(", r"\right)", r"\,", "d", "dx", "$",
    ]
    for _ in range(3000):
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(1, 25)))
        try:
            result = parse_safe_latex(text)
        except ValueError:
            continue
        assert result.kind in latex_module.LATEX_KINDS, text


# ---------------------------------------------------------------------------
# Step 4 review checks (regression tests)
# ---------------------------------------------------------------------------

# 1. Mixed partial derivatives keep their order (no symmetry of mixed partials is assumed)

@pytest.mark.parametrize(
    "latex, applied",
    [
        # d^2 f/(dx dy) = d/dx (d/dy f): y is applied first, then x
        (r"\frac{\partial^{2}}{\partial x \partial y} f", (y, x)),
        (r"\frac{\partial^{2}}{\partial y \partial x} f", (x, y)),
        (r"\frac{\partial^{3}}{\partial x^{2} \partial y} f", (y, x, x)),
        (r"\frac{\partial^{3}}{\partial y \partial x^{2}} f", (x, x, y)),
        (r"\frac{\partial^{3}}{\partial x \partial y \partial z} f", (z, y, x)),
        (r"\frac{\partial^{2}}{\partial x^{2}} f", (x, x)),
    ],
)
def test_mixed_partial_order_is_preserved(latex: str, applied) -> None:
    command = parse_safe_latex(latex).value
    assert command.operation == "partial" and command.variables == applied and command.order == 1


@pytest.mark.parametrize(
    "latex, tampered",
    [
        (r"\frac{\partial^{2}}{\partial x \partial y} f", "partial f wrt x, y"),  # order swapped
        (r"\frac{d^{2}}{dx^{2}} f", "diff f wrt x"),  # order lost
        (r"\frac{d}{dx} f", "diff f wrt y"),  # variable changed
        (r"\int_{0}^{1} x \, dx", "integrate x from 1 to 0 wrt x"),  # bounds swapped
        (r"\int_{0}^{1} x \, dx", "integrate x wrt x"),  # bounds dropped
        (r"\int_{-1}^{1} x \, dx", "integrate x from 1 to 1 wrt x"),  # sign dropped
        (r"\int x \, dy", "integrate x wrt x"),  # differential changed
        (r"\int x \, dx", "integrate x from 0 to 1 wrt x"),  # bounds invented
        (r"\lim_{x \to 0^{+}} \frac{1}{x}", "limit 1/x as x -> 0"),  # direction dropped
        (r"\lim_{x \to 2} x", "limit x as x -> 3"),  # point changed
        (r"\lim_{x \to 2} x", "limit x as y -> 2"),  # variable changed
    ],
)
def test_translator_changes_of_meaning_are_detected(latex: str, tampered: str, monkeypatch) -> None:
    # the command is cross-checked against the LaTeX, independently of the translator
    assert parse_safe_latex(latex).kind == "command"
    original = latex_module.latex_to_mathbridge
    monkeypatch.setattr(  # tamper with the whole command only, not with bounds or points re-read from LaTeX
        latex_module, "latex_to_mathbridge",
        lambda text: tampered if text.startswith(("\\int", "\\lim", "\\frac")) else original(text),
    )
    with pytest.raises(MathSyntaxError, match="translated exactly"):
        parse_safe_latex(latex)


# 2. Exact meaning of bounds, differentials, signs, fractions, exponents and matrix entries

@pytest.mark.parametrize(
    "latex, bounds, variable, expression",
    [
        (r"\int_{-\frac{1}{2}}^{\sqrt{2}} t \, dt", (Rational(-1, 2), sqrt(2)), Symbol("t"), Symbol("t")),
        (r"\int_{a}^{b} x \, dy", (Symbol("a"), Symbol("b")), y, x),
        (r"\int_{0}^{\infty} e^{-x} \, dx", (0, oo), x, exp(-x)),
        (r"\int_{-\pi}^{\pi} \sin(x)^{2} \, dx", (-pi, pi), x, sin(x) ** 2),
        (r"\int_{2^{-1}}^{2^{3}} \frac{1}{x} \, \mathrm{d}x", (Rational(1, 2), 8), x, 1 / x),
    ],
)
def test_integral_meaning(latex: str, bounds, variable, expression) -> None:
    command = parse_safe_latex(latex).value
    assert command.bounds == bounds and command.variables == (variable,) and command.expression == expression


@pytest.mark.parametrize(
    "latex, point, direction",
    [
        (r"\lim_{x \to -1} x", -1, "+-"),
        (r"\lim_{x \to 1^{-}} x", 1, "-"),
        (r"\lim_{x \to 1^-} x", 1, "-"),
        (r"\lim_{x \to 0+} x", 0, "+"),
        (r"\lim_{x \to -\infty} x", -oo, "+-"),
        (r"\lim_{x \to \frac{\pi}{2}} x", pi / 2, "+-"),
    ],
)
def test_limit_meaning(latex: str, point, direction: str) -> None:
    command = parse_safe_latex(latex).value
    assert (command.point, command.direction, command.variables) == (point, direction, (x,))


@pytest.mark.parametrize(
    "latex, expected",
    [
        (r"-x^{2}", -(x**2)),
        (r"(-x)^{2}", x**2),
        (r"2^{-1}", Rational(1, 2)),
        (r"e^{-x^{2}}", exp(-(x**2))),
        (r"x^{2^{3}}", x**8),
        (r"\frac{a}{b}^{2}", (Symbol("a") / Symbol("b")) ** 2),
        (r"\frac{-1}{2} - \frac{1}{-2}", 0),
        (r"\frac{1}{2}x^{2}", x**2 / 2),
        (r"1 - \frac{x - 1}{2}", 1 - (x - 1) / 2),
        (r"\sqrt[3]{x^{2}}", (x**2) ** Rational(1, 3)),  # not x^(2/3) for complex x
        (r"\frac{1}{\sqrt{x}}", 1 / sqrt(x)),
        (r"x^{-\frac{1}{2}}", 1 / sqrt(x)),
    ],
)
def test_expression_meaning(latex: str, expected) -> None:
    assert parse_safe_latex(latex).value == expected


def test_matrix_entry_meaning() -> None:
    latex = r"\begin{pmatrix} -\frac{1}{2} & -\sqrt{2} & x^{2} \\ |{-3}| & 2^{-1} & \frac{x}{-2} \end{pmatrix}"
    assert parse_safe_latex(latex).value.matrix == ImmutableMatrix(
        [[Rational(-1, 2), -sqrt(2), x**2], [3, Rational(1, 2), -x / 2]]
    )


@pytest.mark.parametrize(
    "latex",
    [
        r"\begin{pmatrix} 1 & 2 \\ \\ 3 & 4 \end{pmatrix}",  # empty row (the translator drops it)
        r"\begin{pmatrix} \\ 1 \end{pmatrix}",
        r"\begin{pmatrix} {1 & 2} \end{pmatrix}",  # '&' inside braces
        r"\begin{pmatrix} \frac{1 & 2}{3} \end{pmatrix}",
        r"\begin{pmatrix} 1 \\ {2 \\ 3} \end{pmatrix}",
        r"\begin{pmatrix} 1 & 2 \\quad 3 & 4 \end{pmatrix}",  # '\\' glued to a command
        r"\begin{pmatrix} 1 \\\\ 2 \end{pmatrix}",
        r"\begin{pmatrix} 1 \\, 2 \end{pmatrix}",
        r"\begin{pmatrix} 1 \\mathrm{d} \end{pmatrix}",
        r"\begin{pmatrix} 1 & & 2 \end{pmatrix}",
    ],
)
def test_matrix_structure_cannot_change_meaning(latex: str) -> None:
    with pytest.raises(ValueError):
        parse_safe_latex(latex)


def test_trailing_row_separator_is_standard_latex() -> None:
    latex = r"\begin{pmatrix} 1 & 2 \\ 3 & 4 \\ \end{pmatrix}"
    assert parse_safe_latex(latex).value.matrix == ImmutableMatrix([[1, 2], [3, 4]])


@pytest.mark.parametrize("latex", [r"\int x \, dx + 1", r"\int x \, dx \, dy", r"\int dx \, x"])
def test_misplaced_differentials_are_rejected(latex: str) -> None:
    with pytest.raises(ValueError):
        parse_safe_latex(latex)


# 3. Unsupported commands cannot slip through normalization

@pytest.mark.parametrize(
    "latex",
    [
        r"x^\text{a}", r"x^\operatorname{eval}", r"x_\text{a}", r"x^{\text{a}}", r"\mathrm{\text{a}}",
        r"\mathrm{ab}", r"\mathrm{}", r"\mathrm x", "\\\ntext{a}", "\\ text{a}", r"x^\frac{1}{2}", r"x^\sqrt{2}",
        r"x^\begin{pmatrix} 1 \end{pmatrix}", r"\begin{pmatrix} 1 \end{pmatrix}^\text{T}", r"e^\infinity",
        "x^\\π", r"\sin\text{x}", r"\Sin x", r"\SIN x", r"\sinx", r"\begin {pmatrix}1\end {pmatrix}",
        r"\begin{pmatrix*} 1 \end{pmatrix*}", r"\begin{matrix}1\end{matrix}\begin{matrix}2\end{matrix}\text{}",
    ],
)
def test_normalization_cannot_smuggle_commands(latex: str) -> None:
    with pytest.raises(ValueError):
        parse_safe_latex(latex)


def test_normalization_only_braces_superscripts() -> None:
    assert latex_module._normalize(r"x^2 + e^\pi + y_1") == r"x^{2} + e^{\pi} + y_1"
    assert latex_module._normalize(r"\lim_{x \to 0^+} x") == r"\lim_{x \to 0^{+}} x"


# 4. Adversarial allowlisted input: bounded time, recursion and expansion

def _alternating(depth: int) -> str:
    text = "x"
    for level in range(depth):
        text = rf"\frac{{{text}}}{{2}}" if level % 2 else rf"\sqrt{{{text}}}"
    return text


_ADVERSARIAL = [
    _alternating(10), r"\sqrt{x}" * 99, r"\frac{1}{x}+" * 99 + "1", r"\lvert x " * 99, "|x|" * 666,
    r"\int x " + "d x " * 400, r"\log_{2}" * 99 + "x", "x^{2}" * 400, "|{" * 10 + "x" + "}|" * 10,
    r"\begin{pmatrix}" + (" & ".join(["|x|"] * 8) + r" \\ ") * 8 + r"\end{pmatrix}", r"\sqrt[3]{x}" * 50,
    r"\frac{\partial^{10}}{" + r"\partial x " * 10 + "} x", "x" + " " * 1998 + "y", r"\frac{" * 10 + "1" + "}{2}" * 10,
    "d" * 1999, r"\lvert " * 20 + "x" + r"\rvert " * 20, r"\frac{d}{dx}" * 99, "x^{" * 20 + "2" + "}" * 20,
]


@pytest.mark.parametrize("latex", _ADVERSARIAL, ids=range(len(_ADVERSARIAL)))
def test_translation_expansion_is_bounded(latex: str) -> None:
    latex = latex[:MAX_LATEX_LENGTH]
    try:
        normalized = latex_module._normalize(latex_module._strip_delimiters(latex))
        latex_module._check_structure(normalized)
    except ValueError:
        return
    try:
        translated = latex_module._translate(normalized)
    except ValueError:
        return
    assert len(translated) <= 2 * len(latex) + 10  # at most |x| -> abs(x)


def test_adversarial_inputs_finish_quickly_in_isolation() -> None:
    timeout = 60
    code = _RUNNER.replace("CPU_SECONDS", str(timeout)).replace("REPO_ROOT", repr(str(REPO_ROOT)))
    completed = subprocess.run(
        [sys.executable, "-I", "-c", code], input=json.dumps([t[:MAX_LATEX_LENGTH] for t in _ADVERSARIAL]),
        capture_output=True, text=True, timeout=timeout, check=False,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    for text, outcome, seconds in json.loads(completed.stdout):
        assert not outcome.startswith("UNEXPECTED"), (text, outcome)
        assert seconds < 1.0, (text, seconds)


# 5. No fallback to the old parsers

@pytest.mark.parametrize("latex", _TRANSLATOR_TEST_INPUTS + _TRANSLATOR_TEST_MULTIPLE + [r"\frac{1}{2", "x^10"])
def test_no_legacy_parser_is_ever_called(latex: str, monkeypatch) -> None:
    from mathbridge.parser import expression_parser, matrix_parser

    def _boom(*args, **kwargs):
        raise AssertionError("legacy parser called")

    monkeypatch.setattr(expression_parser, "parse_math_input", _boom)
    monkeypatch.setattr(matrix_parser, "parse_matrix_command", _boom)
    monkeypatch.setattr(matrix_parser, "parse_matrix_expr", _boom)
    monkeypatch.setattr(sympy_parser, "parse_expr", _boom)
    try:
        parse_safe_latex(latex)
    except ValueError:
        pass
