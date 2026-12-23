"""Step 4B-4: LaTeX semantic correctness on every route (plain, equation, integral, limit, derivative,
ODE, matrix).

The shared translator binds some exponents to the wrong part (\\log_{10} x^{2} -> (log x)^2,
\\sqrt[3]{x}^{2} -> x^(1/9), \\ln\\sqrt[3]{x} -> (ln x)^(1/3), \\sin{x}^{2} -> (sin x)^2) and reads a
double superscript x^{2}^{3} as x^(2^3), which LaTeX itself refuses. These forms must be rejected with
an actionable message; explicitly grouped forms must give the mathematically correct result.

Expected values are written by hand from the mathematics, never taken from the code under test.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from sympy import Function, Integer, Rational, Symbol, cos, exp, log, sin, sqrt

from mathbridge.parser import latex as latex_module
from mathbridge.parser.latex import parse_safe_latex
from mathbridge.parser.limits import LimitExceededError
from mathbridge.parser.tokenizer import AmbiguousNotationError, MathSyntaxError

REPO_ROOT = Path(__file__).resolve().parents[1]
x, y = Symbol("x"), Symbol("y")

# Each form the translator would silently misread, with the token its error message must name.
_MISBOUND = [
    (r"\log_{10} x^{2}", r"\log_{b}"),  # means log_10(x^2), not (log_10 x)^2
    (r"\sqrt[3]{x}^{2}", r"\sqrt[n]"),  # means x^(2/3), not x^(1/9)
    (r"\ln\sqrt[3]{x}", r"\sqrt[n]"),  # means ln(x^(1/3)), not (ln x)^(1/3)
    (r"\sin{x}^{2}", r"\sin"),  # braces are invisible in LaTeX: prints as sin x^2
    (r"\sqrt[3]{x}!", r"\sqrt[n]"),  # means (x^(1/3))!, not x^((1/3)!)
    (r"\ln{x}^{2}", r"\ln"),
    (r"\exp{x}^{2}", r"\exp"),
    (r"\cos\frac{x}{2}^{2}", r"\cos"),
    (r"\log_{2} x!", r"\log_{b}"),
]


def _routes(form: str) -> list[str]:
    """The same form on every route that accepts an arbitrary expression."""
    return [
        form,  # plain expression
        rf"y = {form}",  # equation
        rf"\int {form} \, dx",  # indefinite single integral
        rf"\int_{{1}}^{{2}} {form} \, dx",  # definite single integral
        rf"\lim_{{x \to 1}} {form}",  # limit
        rf"\frac{{d}}{{dx}} {form}",  # derivative
        rf"\frac{{dy}}{{dx}} = {form}",  # ODE
        rf"\begin{{pmatrix}} {form} & 1 \\ 0 & 1 \end{{pmatrix}}",  # matrix
    ]


_MISBOUND_CASES = [(latex, token) for form, token in _MISBOUND for latex in _routes(form)]


@pytest.mark.parametrize("latex, token", _MISBOUND_CASES)
def test_misbound_forms_are_rejected_on_every_route(latex: str, token: str) -> None:
    with pytest.raises(AmbiguousNotationError) as error:
        parse_safe_latex(latex)
    message = str(error.value)
    assert token in message and "parentheses" in message


@pytest.mark.parametrize("form, token", _MISBOUND)
def test_misbound_forms_stay_rejected_in_multiple_integrals(form: str, token: str) -> None:
    for latex in (rf"\iint {form} \, dx \, dy", rf"\int_{{0}}^{{1}}\int_{{0}}^{{1}} {form} \, dx \, dy"):
        with pytest.raises(AmbiguousNotationError, match="integrand"):
            parse_safe_latex(latex)


# ---------------------------------------------------------------------------
# Explicit grouping gives the correct mathematics
# ---------------------------------------------------------------------------

_GROUPED = [
    # logarithms: log_b(u) = ln(u) / ln(b)
    (r"\log_{10}(x^{2})", log(x**2) / log(10)),
    (r"(\log_{10} x)^{2}", (log(x) / log(10)) ** 2),
    (r"\log_{10}(x)^{2}", (log(x) / log(10)) ** 2),  # f(x)^2 = (f(x))^2: unchanged, accepted convention
    (r"\log_{2} x + 1", log(x) / log(2) + 1),
    (r"\log_{10} 100", Integer(2)),
    (r"\left|\log_{2} x\right|", abs(log(x) / log(2))),
    # radicals: sqrt[n]{u} = u^(1/n)
    (r"\left(\sqrt[3]{x}\right)^{2}", x ** Rational(2, 3)),
    (r"(\sqrt[3]{x})^{2}", x ** Rational(2, 3)),
    (r"\sqrt[3]{x^{2}}", (x**2) ** Rational(1, 3)),
    (r"\sqrt[3]{x}", x ** Rational(1, 3)),
    (r"\sqrt{x}^{2}", x),  # \sqrt without an index is unaffected: (x^(1/2))^2 = x
    (r"\ln(\sqrt[3]{x})", log(x ** Rational(1, 3))),
    (r"\ln\left(\sqrt[3]{x}\right)", log(x ** Rational(1, 3))),
    (r"(\ln x)^{2}", log(x) ** 2),
    (r"\ln(x)^{2}", log(x) ** 2),
    (r"\ln x^{2}", log(x**2)),
    # trigonometric
    (r"\sin(x)^{2}", sin(x) ** 2),
    (r"(\sin x)^{2}", sin(x) ** 2),
    (r"\left(\sin x\right)^{2}", sin(x) ** 2),
    (r"\sin^{2} x", sin(x) ** 2),
    (r"\sin(x^{2})", sin(x**2)),
    (r"\sin x^{2}", sin(x**2)),  # LaTeX prints sin x^2; read as sin(x^2), unchanged
    (r"\sin{x}", sin(x)),
    (r"\cos\left(\frac{x}{2}\right)^{2}", cos(x / 2) ** 2),
    (r"\exp(x)^{2}", exp(2 * x)),
    (r"\frac{1}{x}^{2}", x**-2),
]


@pytest.mark.parametrize("latex, expected", _GROUPED)
def test_grouped_forms_are_parsed_correctly(latex: str, expected) -> None:
    result = parse_safe_latex(latex)
    assert result.kind == "expression"
    assert result.value == expected


@pytest.mark.parametrize("latex, expected", _GROUPED)
def test_grouped_forms_in_single_integrals(latex: str, expected) -> None:
    for text in (rf"\int {latex} \, dx", rf"\int_{{1}}^{{2}} {latex} \, dx"):
        command = parse_safe_latex(text).value
        assert command.operation == "integrate" and command.expression == expected


@pytest.mark.parametrize("latex, expected", _GROUPED[:3] + _GROUPED[6:9] + _GROUPED[16:19])
def test_grouped_forms_in_multiple_integrals(latex: str, expected) -> None:
    command = parse_safe_latex(rf"\int_{{0}}^{{1}}\int_{{1}}^{{2}} {latex} \, dx \, dy").value
    assert command.operation == "multi_integrate" and command.expression == expected


def test_grouped_forms_on_other_routes() -> None:
    lhs, rhs = parse_safe_latex(r"y = \left(\sqrt[3]{x}\right)^{2}").value
    assert (lhs, rhs) == (y, x ** Rational(2, 3))
    limit = parse_safe_latex(r"\lim_{x \to 0} \frac{\sin(x)^{2}}{x}").value
    assert limit.operation == "limit" and limit.expression == sin(x) ** 2 / x
    derivative = parse_safe_latex(r"\frac{d}{dx} \log_{10}(x^{2})").value
    assert derivative.operation == "diff" and derivative.expression == log(x**2) / log(10)
    ode = parse_safe_latex(r"\frac{dy}{dx} = (\sin x)^{2}").value
    assert ode.rhs == sin(x) ** 2 and ode.function == Function("y")(x)
    matrix = parse_safe_latex(r"\begin{pmatrix} (\sin x)^{2} & \sqrt[3]{8} \\ \log_{2}(8) & 1 \end{pmatrix}").value
    assert list(matrix.matrix) == [sin(x) ** 2, 2, 3, 1]


# ---------------------------------------------------------------------------
# Repeated superscripts and subscripts
# ---------------------------------------------------------------------------

_DOUBLE_SUPERSCRIPTS = [
    r"x^{2}^{3}", r"x^2^3", r"x^{2}^3", r"x^2^{3}", r"x^{2} ^{3}", "x^{2}\n^{3}",
    r"e^{x}^{2}", r"2^{3}^{2}", r"x^{2}_{1}^{3}", r"x_1^{2}^{3}", r"(x+1)^{2}^{3}", r"{x^{2}}^{3}^{4}",
    r"x^{\pi}^{2}", r"x^{y^{2}^{3}}", r"\sin^{2}^{3} x",
]
_DOUBLE_SUBSCRIPTS = [r"x_{1}_{2}", r"x_1_2", r"x_1_{2}", r"x_{1}_2", r"x_1^{2}_{3}", r"x_{\alpha}_{1}"]


@pytest.mark.parametrize("form", _DOUBLE_SUPERSCRIPTS)
def test_double_superscripts_are_rejected(form: str) -> None:
    for latex in (form, rf"y = {form}", rf"\int {form} \, dx", rf"\iint {form} \, dx \, dy", rf"\lim_{{x \to 1}} {form}"):
        with pytest.raises(AmbiguousNotationError) as error:
            parse_safe_latex(latex)
        message = str(error.value)
        # both readings are offered: power of a power (exponents multiply) and nested exponentiation
        assert "{x^{a}}^{b}" in message and "x^{a b}" in message and "x^{a^{b}}" in message


@pytest.mark.parametrize("form", _DOUBLE_SUBSCRIPTS)
def test_double_subscripts_are_rejected(form: str) -> None:
    for latex in (form, rf"\int {form} \, dx"):
        with pytest.raises(AmbiguousNotationError, match="one subscript"):
            parse_safe_latex(latex)


@pytest.mark.parametrize("latex", [r"\lim_{x \to 0}_{1} x", r"\begin{pmatrix} 1 & 2 \end{pmatrix}^{T}^{2}"])
def test_repeated_scripts_on_operators_are_rejected(latex: str) -> None:
    with pytest.raises(AmbiguousNotationError, match="Two (?:sub|super)scripts"):
        parse_safe_latex(latex)


@pytest.mark.parametrize("latex", [
    r"\int_{0}^{1}_{2} x \, dx", r"\int^{1}_{0}^{2} x \, dx", r"\int_{0}_{1} x \, dx", r"\int^{1}^{2} x \, dx",
    r"\iint_{0}_{1} x \, dx \, dy", r"\int_{0}^{1}^{2}\int_{0}^{1} x \, dx \, dy",
])
def test_repeated_scripts_on_integral_signs_keep_their_bound_errors(latex: str) -> None:
    with pytest.raises(MathSyntaxError, match="bounds|Bounds"):  # from the integral readers, as before 4B-4
        parse_safe_latex(latex)


@pytest.mark.parametrize("latex, expected", [
    (r"{x^{2}}^{3}", x**6),  # (x^2)^3 = x^6
    (r"(x^{2})^{3}", x**6),
    (r"\left(x^{2}\right)^{3}", x**6),
    (r"x^{2^{3}}", x**8),  # x^(2^3) = x^8
    (r"x^{2 \cdot 3}", x**6),
    (r"{e^{x}}^{2}", exp(2 * x)),
    (r"e^{x^{2}}", exp(x**2)),
    (r"x_1^{2}", Symbol("x_1") ** 2),
    (r"x_1^2 + x_2^2", Symbol("x_1") ** 2 + Symbol("x_2") ** 2),
    (r"x^{2} y^{3}", x**2 * y**3),
    (r"x^{2} \cdot x^{3}", x**5),
    (r"\sqrt[3]{x}", x ** Rational(1, 3)),
    (r"2^{-1}", Rational(1, 2)),
])
def test_valid_scripts_are_kept(latex: str, expected) -> None:
    assert parse_safe_latex(latex).value == expected


@pytest.mark.parametrize("latex", [r"x_{1}^{2}", r"x^{2}_{1}", r"x_1^{2}", r"x^{2}_1", r"\int_{0}^{1}", r"\int^{1}_{0}",
                                   r"{x^{2}}^{3}", r"x^{a_{1}^{2}}", r"x^{2}y^{3}", r"x^{2}'", r"\lim_{x \to 0^{+}}"])
def test_one_superscript_and_one_subscript_pass_the_script_check(latex: str) -> None:
    # x_{1}^{2} and x^{2}_{1} are valid LaTeX; braced subscripts are rejected later, as before 4B-4
    latex_module._check_repeated_scripts(latex_module._normalize(latex))


def test_operator_scripts_and_limits_are_kept() -> None:
    definite = parse_safe_latex(r"\int_{0}^{1} x^{2} \, dx").value
    assert definite.expression == x**2 and definite.bounds == (0, 1)
    upside = parse_safe_latex(r"\int^{1}_{0} x \, dx").value
    assert upside.bounds == (0, 1)
    one_sided = parse_safe_latex(r"\lim_{x \to 0^{+}} \frac{1}{x}").value
    assert one_sided.operation == "limit" and one_sided.direction == "+"
    matrix = parse_safe_latex(r"\begin{pmatrix} 1 & 1 \\ 0 & 1 \end{pmatrix}^{3}").value
    assert list(matrix.matrix) == [1, 3, 0, 1]


def test_braced_subscripts_are_still_unsupported() -> None:
    with pytest.raises(MathSyntaxError):
        parse_safe_latex(r"x_{1}^{2}")


# ---------------------------------------------------------------------------
# Resource limits still apply first, and the new checks stay linear
# ---------------------------------------------------------------------------

def test_limits_still_apply() -> None:
    for latex, name in [
        ("x" + "^{x" * 25 + "}" * 25, "max_latex_depth"),
        (r"+".join([r"\log_{2}(x)"] * 101), "max_latex_commands"),
        ("x^{2}" * 500, "max_latex_length"),
        ("{x}^{2}+" * 240 + "x", "max_input_length"),  # translated output still bounded
    ]:
        with pytest.raises(LimitExceededError) as error:
            parse_safe_latex(latex)
        assert error.value.limit_name == name


# ---------------------------------------------------------------------------
# Review round 1: scripts with no visible base, route delimiters, braced functions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("latex", [
    r"\int \, ^{2}^{3} x \, dx", r"\int \quad ^{2}^{3} x \, dx", r"\int \, _{1}_{2} x \, dx", r"\int \, ^{2} x \, dx",
    r"\int \, _{0}^{1} x \, dx", r"\int_{0} \, ^{1} x \, dx", r"\int \! _{0}^{1} x \, dx", r"\int \qquad _{0}^{1} x \, dx",
    r"\int \displaystyle _{0}^{1} x \, dx", r"\int \; _{0}^{1} x \, dx", r"\int \: _{0}^{1} x \, dx",
    r"\iint \, ^{2}^{3} x \, dx \, dy", r"\int \, _{0}^{1}\int_{0}^{1} x \, dx \, dy",
    r"\int_{0}^{1}\int \, _{0}^{1} x \, dx \, dy",
    r"\lim_{x \to 0} \, ^{2} x", r"\lim \, _{x \to 0} x", r"\lim_{x \to 0} \quad ^{2} x",
    r"\frac{d}{dx} \, ^{2} x", r"x \, ^{2}", r"x^{2}\,^{3}", r"x^{2}\quad^{3}", r"^{2} x", r"_{1} x", r"y = x \, ^{2}",
    r"\begin{pmatrix} 1 & ^{2} \end{pmatrix}", r"\begin{pmatrix} 1 \\ ^{2} \end{pmatrix}",
    r"\begin{pmatrix} 1 \end{pmatrix} \, ^{T}", r"\frac{dy}{dx} = x \, ^{2}",
])
def test_scripts_without_a_visible_base_are_rejected(latex: str) -> None:
    # TeX puts a script after spacing on an empty base; the translator would silently drop it
    with pytest.raises(AmbiguousNotationError, match="nothing before it"):
        parse_safe_latex(latex)


@pytest.mark.parametrize("latex, message", [
    ("\\int\n^{2}^{3} x \\, dx", "bounds"),  # newlines are spaces in TeX: the reader now sees both scripts
    ("\\int\n_{1}_{2} x \\, dx", "bounds"),
    ("\\lim_{x \\to 0}\n^{2} x", "superscript"),
    ("\\iint\r\n_{0}^{1} x \\, dx \\, dy", "Bounds"),
])
def test_newline_separated_operator_scripts_are_read(latex: str, message: str) -> None:
    with pytest.raises(MathSyntaxError, match=message):
        parse_safe_latex(latex)


@pytest.mark.parametrize("latex", [
    r"\int_{0}^{1} x^{2} \, dx", r"\int _{0} ^{1} x^{2} \, dx", "\\int\n_{0}^{1} x^{2} \\, dx",
    "\\int\t_{0}\n^{1}\nx^{2} \\, dx", r"\int_{0}^{1} \, x^{2} \, dx", r"\int^{1}_{0} x^{2} \, dx",
])
def test_spaced_integral_bounds_are_kept(latex: str) -> None:
    command = parse_safe_latex(latex).value
    assert command.expression == x**2 and command.bounds == (0, 1)


def test_spaced_bounds_in_limits_and_multiple_integrals_are_kept() -> None:
    limit = parse_safe_latex("\\lim\n_{x \\to 0}\n\\frac{\\sin(x)}{x}").value
    assert limit.operation == "limit" and limit.point == 0
    double = parse_safe_latex("\\int_{0}^{1}\n\\int _{0} ^{2} x y \\, dx \\, dy").value
    assert double.multi_bounds == ((0, 2), (0, 1)) and double.expression == x * y


_LOG10_X = log(x) / log(10)


@pytest.mark.parametrize("latex, lhs, rhs", [
    (r"\log_{10} x = 2", _LOG10_X, 2),
    (r"2 = \log_{10} x", 2, _LOG10_X),
    (r"\log_{2} x = \log_{3} y", log(x) / log(2), log(y) / log(3)),
    (r"\log_{10} x=2", _LOG10_X, 2),
])
def test_logarithms_before_route_delimiters_in_equations(latex: str, lhs, rhs) -> None:
    assert parse_safe_latex(latex).value == (lhs, rhs)


@pytest.mark.parametrize("position", range(4))
def test_logarithms_in_every_matrix_position(position: int) -> None:
    entries = ["1", "0", "0", "1"]
    entries[position] = r"\log_{2} x"
    latex = rf"\begin{{pmatrix}} {entries[0]} & {entries[1]} \\ {entries[2]} & {entries[3]} \end{{pmatrix}}"
    expected = [1, 0, 0, 1]
    expected[position] = log(x) / log(2)
    assert list(parse_safe_latex(latex).value.matrix) == expected


def test_logarithms_before_other_delimiters() -> None:
    column = parse_safe_latex(r"\begin{bmatrix} \log_{2} 8 \\ \log_{3} 9 \end{bmatrix}").value
    assert list(column.matrix) == [3, 2]
    ode = parse_safe_latex(r"\frac{dy}{dx} = \log_{2} x, y(1) = 0").value
    assert ode.rhs == log(x) / log(2) and len(ode.initial_conditions) == 1


@pytest.mark.parametrize("latex", [
    r"\log_{10} x^{2} = 2", r"2 = \log_{10} x^{2}", r"\log_{2} x y = 1", r"\log_{2} x \cdot 3 = 1",
    r"\begin{pmatrix} \log_{2} x^{2} & 1 \end{pmatrix}", r"\begin{pmatrix} 1 & \log_{2} x y \end{pmatrix}",
    r"\begin{pmatrix} 1 \\ \log_{2} x! \end{pmatrix}",
])
def test_misbound_logarithms_near_delimiters_stay_rejected(latex: str) -> None:
    with pytest.raises(AmbiguousNotationError, match=r"\\log_\{b\}"):
        parse_safe_latex(latex)


_BRACED_FUNCTIONS = [
    (r"{\sin x}^{2}", r"\sin"), (r"{\ln x}^{2}", r"\ln"), (r"{\log_{2} x}^{2}", r"\log"), (r"{\sin{x}}^{2}", r"\sin"),
    (r"{\sin(x)}^{2}", r"\sin"), (r"{2 \cos x}^{2}", r"\cos"), (r"{{\sin x}}^{2}", r"\sin"), (r"{\sin x}!", r"\sin"),
    (r"{\sin x} ^{2}", r"\sin"), (r"{\exp x}^{2}", r"\exp"), (r"{x \tan x}^{2}", r"\tan"),
]


@pytest.mark.parametrize("form, name", _BRACED_FUNCTIONS)
def test_bare_braces_holding_a_function_before_a_script_are_rejected(form: str, name: str) -> None:
    # braces print nothing: {\sin x}^{2} prints like \sin x^{2} = sin(x^2), but TeX means (sin x)^2
    for latex in (form, rf"y = {form}", rf"\int {form} \, dx", rf"\iint {form} \, dx \, dy"):
        with pytest.raises(AmbiguousNotationError) as error:
            parse_safe_latex(latex)
        message = str(error.value)
        assert f"({name} x)^{{2}}" in message and f"{name}(x^{{2}})" in message


@pytest.mark.parametrize("latex, expected", [
    (r"{\sqrt[3]{x}}^{2}", x ** Rational(2, 3)),  # the radical's bar is visible: (x^(1/3))^2
    (r"{x+1}^{2}", (x + 1) ** 2),  # unchanged: no function inside
    (r"\frac{\sin x}{2}^{2}", (sin(x) / 2) ** 2),  # \frac is one visible atom
    (r"\sqrt{\sin x}^{2}", sin(x)),  # (sqrt(sin x))^2 = sin x
    (r"x^{\sin x}", x ** sin(x)),  # a script's own braces are not bare
    (r"\sin {x^{2}}", sin(x**2)),
    (r"{\sin x}", sin(x)),
    (r"{\sin x} + 1", sin(x) + 1),
    (r"(\sin x)^{2}", sin(x) ** 2),
    (r"\left(\ln x\right)^{2}", log(x) ** 2),
    (r"(\log_{2} x)^{2}", (log(x) / log(2)) ** 2),
])
def test_grouped_forms_whose_readings_agree_are_kept(latex: str, expected) -> None:
    assert parse_safe_latex(latex).value == expected


# ---------------------------------------------------------------------------
# Adversarial input through the public entry point, in a CPU-limited subprocess
# ---------------------------------------------------------------------------

_RUNNER = r"""
import json, resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (CPU_SECONDS, CPU_SECONDS))
sys.path.insert(0, REPO_ROOT)
from mathbridge.parser.latex import parse_safe_latex
outcomes = []
for text in json.loads(sys.stdin.read()):
    try:
        outcomes.append(parse_safe_latex(text).kind)
    except Exception as exc:
        outcomes.append(getattr(exc, "limit_name", None) or type(exc).__name__)
print(json.dumps(outcomes))
"""

_ADVERSARIAL = [
    # long valid prefixes, the malformed part last: every check must scan to the end
    ("x+" * 994 + "x^{2}^{3}", "AmbiguousNotationError"),
    ("x+" * 994 + r"x\,^{2}", "AmbiguousNotationError"),
    ("{x}+" * 496 + r"{\sin x}^{2}", "AmbiguousNotationError"),
    (r"\sin x+" * 99 + r"\sin{x}^{2}", "AmbiguousNotationError"),
    (r"\log_{2} x+" * 99 + r"\log_{2} x^{2}", "AmbiguousNotationError"),
    ("|" + r"\log_{2} x+" * 98 + r"\log_{2} x^{2}|", "AmbiguousNotationError"),  # every '|' counted per \log_{b}
    (r"\int " + "x+" * 990 + r"x^{2}^{3} \, dx", "AmbiguousNotationError"),
    # nested groups to the depth limit
    ("{" * 20 + r"\sin x" + "}" * 20 + "^{2}", "AmbiguousNotationError"),
    ("{" * 20 + "x" + "}" * 20 + "^{2}", "expression"),
    ("{" * 21 + "x" + "}" * 21, "max_latex_depth"),
    ("x" + "^{x" * 19 + "}" * 19, "max_depth"),  # a power tower: the safe parser's own depth limit
    # command-count and length boundaries
    (r"\sin x+" * 99 + r"\sin x", "expression"),  # 100 commands: allowed
    (r"\sin x+" * 100 + r"\sin x", "max_latex_commands"),
    ("x+" * 149 + "x", "expression"),  # 299 tokens: allowed
    ("x+" * 150 + "x", "max_tokens"),  # 301 tokens
    ("x" + " " * 1990 + "+1", "expression"),  # long whitespace run: scanned, translated, within limits
    ("x" * 1001, "max_input_length"),
    ("x" * 2001, "max_latex_length"),
    ("{x}^{2}+" * 240 + "x", "max_input_length"),  # translated output still bounded
]


def test_adversarial_inputs_through_the_public_entry_point() -> None:
    timeout = 60
    code = _RUNNER.replace("CPU_SECONDS", str(timeout)).replace("REPO_ROOT", repr(str(REPO_ROOT)))
    completed = subprocess.run(
        [sys.executable, "-I", "-c", code], input=json.dumps([text for text, _ in _ADVERSARIAL]),
        capture_output=True, text=True, timeout=timeout, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == [outcome for _, outcome in _ADVERSARIAL]
