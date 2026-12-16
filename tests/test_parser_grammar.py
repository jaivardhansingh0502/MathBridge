"""Mathematical correctness of the safe parser.

Every expected value is written by hand with SymPy constructors and Python operators
(e.g. x**2 + 5*x), never produced by the parser under test.
"""

import pytest
from sympy import (
    Abs,
    E,
    Float,
    I,
    Integer,
    Max,
    Min,
    Rational,
    Symbol,
    acos,
    acsc,
    asin,
    atan,
    cbrt,
    ceiling,
    cos,
    cosh,
    csc,
    exp,
    factorial,
    floor,
    log,
    oo,
    pi,
    sec,
    sign,
    sin,
    sinh,
    sqrt,
    tan,
)

from mathbridge.parser.builder import CONSTANTS, FUNCTIONS, parse_safe_equation, parse_safe_expression
from mathbridge.parser.tokenizer import FUNCTION_ARITY, AmbiguousNotationError, MathSyntaxError

x, y, z, a, b, c, r, t = (Symbol(name) for name in "xyzabcrt")


def P(text: str):
    return parse_safe_expression(text)


# ---------------------------------------------------------------------------
# Arithmetic, precedence and associativity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2 + 3 * 4", Integer(14)),
        ("(2 + 3) * 4", Integer(20)),
        ("10 - 4 - 3", Integer(3)),  # left-associative
        ("100 / 10 / 5", Integer(2)),  # left-associative
        ("2^3^2", Integer(512)),  # right-associative: 2^(3^2)
        ("2**3**2", Integer(512)),
        ("(2^3)^2", Integer(64)),
        ("-2^2", Integer(-4)),  # unary minus binds looser than ^
        ("(-2)^2", Integer(4)),
        ("-x^2", -(x**2)),
        ("2^-1", Rational(1, 2)),
        ("2^-x", 2 ** (-x)),
        ("x^-1", 1 / x),
        ("--x", x),
        ("+x", x),
        ("x - -y", x + y),
        ("x * -y", -x * y),
        ("1/3", Rational(1, 3)),
        ("x/2", x / 2),
        ("x/2*y", x * y / 2),
        ("a/b/c", a / (b * c)),
        ("3!", Integer(6)),
        ("2^3!", Integer(64)),  # factorial binds tighter than ^
        ("(x+1)!", factorial(x + 1)),
        ("0^0", Integer(1)),
    ],
)
def test_precedence_and_associativity(text: str, expected) -> None:
    assert P(text) == expected


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("42", Integer(42)),
        ("007", Integer(7)),
        ("0.5", Float("0.5")),
        (".5", Float("0.5")),
        ("2.", Float("2.0")),
        ("2.5e-3", Float("0.0025")),
        ("1e5", Float("100000")),
        ("3E2", Float("300")),
        ("0.1*x^2", Float("0.1") * x**2),
    ],
)
def test_numeric_literals(text: str, expected) -> None:
    assert P(text) == expected


def test_scientific_notation_needs_digits_after_e() -> None:
    assert P("2e") == 2 * E  # 'e' alone is Euler's number
    assert P("2e x") == 2 * E * x


# ---------------------------------------------------------------------------
# Implicit multiplication
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2x", 2 * x),
        ("2 x", 2 * x),
        ("2(x+1)", 2 * (x + 1)),
        ("x(x+1)", x * (x + 1)),
        ("(x+1)(x-1)", (x + 1) * (x - 1)),
        ("xy", x * y),
        ("xyz", x * y * z),
        ("xy(x+1)", x * y * (x + 1)),
        ("2xy", 2 * x * y),
        ("x y", x * y),
        ("x^2(x + 1)", x**2 * (x + 1)),
        ("pi r^2", pi * r**2),
        ("2 sin x cos x", 2 * sin(x) * cos(x)),
        ("x sin(x)", x * sin(x)),
        ("sin(x)cos(x)", sin(x) * cos(x)),
        ("(1/2)x", x / 2),
        ("1/(2x)", 1 / (2 * x)),
        ("2√3", 2 * sqrt(3)),
    ],
)
def test_implicit_multiplication(text: str, expected) -> None:
    assert P(text) == expected


def test_power_followed_by_letter_is_rejected_even_with_numeric_base() -> None:
    # The old parser read '2^3x' as 8x. The safe parser applies the same rule as e^2x:
    # an unbracketed exponent followed directly by a letter must be clarified.
    with pytest.raises(AmbiguousNotationError):
        P("2^3x")


# ---------------------------------------------------------------------------
# Variables, Greek letters, constants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("x1", Symbol("x1")),
        ("x12 + x2", Symbol("x12") + Symbol("x2")),
        ("x_1", Symbol("x_1")),
        ("x_max - x_min", Symbol("x_max") - Symbol("x_min")),
        ("2x1", 2 * Symbol("x1")),
        ("theta2", Symbol("theta2")),
        ("alpha + beta", Symbol("alpha") + Symbol("beta")),
        ("gamma*x", Symbol("gamma") * x),
        ("lambda + lamda", Symbol("lambda") + Symbol("lamda")),
        ("Delta x", Symbol("Delta") * x),
        ("θ", Symbol("theta")),
        ("λ", Symbol("lambda")),
        ("θ1", Symbol("theta1")),
        ("pi", pi),
        ("π", pi),
        ("e", E),
        ("E", E),
        ("e^x", exp(x)),
        ("I^2", Integer(-1)),
        ("i", Symbol("i")),  # lower-case i stays a variable, as in the old parser
        ("oo", oo),
        ("inf", oo),
        ("infinity", oo),
        ("∞", oo),
        ("-oo", -oo),
    ],
)
def test_names_and_constants(text: str, expected) -> None:
    assert P(text) == expected


def test_indexed_variables_are_not_split() -> None:
    lhs1, rhs1 = parse_safe_equation("x1 + x2 = 3")
    lhs2, rhs2 = parse_safe_equation("x1 - x2 = 1")
    x1, x2 = Symbol("x1"), Symbol("x2")
    assert lhs1 == x1 + x2 and rhs1 == 3
    assert lhs2 == x1 - x2 and rhs2 == 1
    assert lhs1.free_symbols == {x1, x2}


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("sin(x)", sin(x)),
        ("sin x", sin(x)),
        ("sin 2x", sin(2 * x)),
        ("sin x^2", sin(x**2)),
        ("sin xy", sin(x * y)),
        ("sin x cos x", sin(x) * cos(x)),
        ("sin x + 1", sin(x) + 1),
        ("sin -x", sin(-x)),
        ("sin cos x", sin(cos(x))),
        ("sin^2(x)", sin(x) ** 2),
        ("sin^2 x", sin(x) ** 2),
        ("sin**2(x)", sin(x) ** 2),
        ("sin^(2)(x)", sin(x) ** 2),
        ("sin²(x)", sin(x) ** 2),
        ("sin^-2(x)", sin(x) ** -2),
        ("sec^2(x)", sec(x) ** 2),
        ("cosec(x)", csc(x)),
        ("arcsin(x) + asin(y)", asin(x) + asin(y)),
        ("arccos(x)", acos(x)),
        ("arctan(x)", atan(x)),
        ("arccsc(x)", acsc(x)),
        ("sinh(x) + cosh(x)", sinh(x) + cosh(x)),
        ("ln(x)", log(x)),
        ("ln x", log(x)),
        ("log(x)", log(x)),  # natural log, as in the old parser
        ("log(8, 2)", Integer(3)),
        ("log(x, 10)", log(x, 10)),
        ("exp(2x)", exp(2 * x)),
        ("sqrt(x)", sqrt(x)),
        ("sqrt x", sqrt(x)),
        ("√x", sqrt(x)),
        ("√(x+1)", sqrt(x + 1)),
        ("√(4)", Integer(2)),
        ("cbrt(x)", cbrt(x)),
        ("∛(27)", Integer(3)),
        ("abs(x - 2)", Abs(x - 2)),
        ("floor(2.5)", floor(Float("2.5"))),
        ("ceil(x)", ceiling(x)),
        ("sign(x)", sign(x)),
        ("max(x, 2)", Max(x, 2)),
        ("min(x, y, z)", Min(x, y, z)),
        ("tan(x)/x", tan(x) / x),
    ],
)
def test_functions(text: str, expected) -> None:
    assert P(text) == expected


def test_function_tables_match() -> None:
    assert set(FUNCTION_ARITY) == set(FUNCTIONS)
    assert set(CONSTANTS) == {"pi", "e", "E", "I", "oo", "inf", "infinity"}


# ---------------------------------------------------------------------------
# Unicode notation (the app's own output uses these)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("x² + y³", x**2 + y**3),
        ("x⁻¹", 1 / x),
        ("x¹⁰", x**10),
        ("π·r²", pi * r**2),
        ("x × y", x * y),
        ("x ⋅ y", x * y),
        ("−x", -x),
        ("x − 1", x - 1),
        ("6 ÷ 3", Integer(2)),
        ("α + β", Symbol("alpha") + Symbol("beta")),
    ],
)
def test_unicode_notation(text: str, expected) -> None:
    assert P(text) == expected


# ---------------------------------------------------------------------------
# Equations
# ---------------------------------------------------------------------------


def test_equation_sides() -> None:
    assert parse_safe_equation("x^2 + 5x + 6 = 0") == (x**2 + 5 * x + 6, Integer(0))
    assert parse_safe_equation("2x + 4 = 10") == (2 * x + 4, Integer(10))


@pytest.mark.parametrize("text", ["x = ", "= 2", "x = 2 = 3", "x + 1", "x == 2"])
def test_malformed_equations(text: str) -> None:
    with pytest.raises(MathSyntaxError):
        parse_safe_equation(text)


# ---------------------------------------------------------------------------
# Ambiguous notation: must ask, never guess
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "hint"),
    [
        ("sin^-1(x)", "asin"),
        ("sin^(-1)(x)", "asin"),
        ("sin⁻¹(x)", "asin"),
        ("tan^-1 x", "atan"),
        ("cosec^-1(x)", "acsc"),
        ("ln^-1(x)", "1/ln"),
        ("e^2x", "e^(2x)"),
        ("x^2y", "e^(2x)"),
        ("e^-2x", "e^(2x)"),
        ("1/2x", "1/(2x)"),
        ("1/2(x+1)", "1/(2x)"),
        ("a/bc", "1/(2x)"),
        ("sin x * y", "sin(x)*y"),
        ("sin x/2", "sin(x)*y"),
        ("gamma(x)", "gamma*(...)"),
        ("√x^2", "(√x)^2"),
    ],
)
def test_ambiguous_notation_is_rejected_with_a_hint(text: str, hint: str) -> None:
    with pytest.raises(AmbiguousNotationError) as error:
        P(text)
    assert hint in str(error.value)


# ---------------------------------------------------------------------------
# Unsupported or malformed input: clear MathSyntaxError, never a crash
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("", "enter"),
        ("   ", "enter"),
        ("x +", "ended unexpectedly"),
        ("(x", "Missing ')'"),
        ("x)", "Unmatched ')'"),
        ("()", "Empty brackets"),
        ("sin", "needs an argument"),
        ("sin()", "needs an argument"),
        ("log(x, 2, 3)", "takes 1 to 2"),
        ("x 2", "Missing operator"),
        ("2 3", "Missing operator"),
        ("x!!", "Double factorial"),
        ("sin^x(y)", "whole number"),
        ("sin^1.5(x)", "whole number"),
        ("velocity", "Unknown word"),
        ("hello world", "Unknown word"),
        ("sinx", "write sin(x)"),
        ("sin2x", "write sin(2x)"),
        ("xsin(x)", "x*sin"),
        ("lnx", "write ln(x)"),
        ("log10(x)", "log(x, 10)"),
        ("xpi", "'*' between names"),
        ("x2y", "x*y2"),
        ("Pi", "write 'pi'"),
        ("dx", "differential"),
        ("det", "command word"),
        ("x to y", "English word"),
        ("nan", "not a number"),
        ("x,y", "Commas"),
        ("x = 1", "equation"),
        ("|x|", "Unsupported character '|'"),
        ("x % 2", "Unsupported character '%'"),
        ("[1, 2]", "Unsupported character '['"),
        ("x;y", "Unsupported character ';'"),
        ("√-4", "brackets after a root"),
        ("ｘ", "Unsupported character"),
        ("x​", "U+200B"),
        ("∫x", "Unsupported character '∫'"),
    ],
)
def test_malformed_input_gives_clear_errors(text: str, fragment: str) -> None:
    with pytest.raises(ValueError) as error:
        P(text)
    assert fragment in str(error.value)


def test_error_messages_include_position() -> None:
    with pytest.raises(MathSyntaxError) as error:
        P("x + $")
    assert error.value.position == 4
    assert "(at position 5)" in str(error.value)


@pytest.mark.parametrize("text", ["1/0", "0^-1", "(-1)!", "1/(x-x)", "log(0)", "oo - oo"])
def test_undefined_values_are_rejected(text: str) -> None:
    with pytest.raises(ValueError, match="undefined|Undefined"):
        P(text)
