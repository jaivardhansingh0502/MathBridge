"""Tests for the standalone safe matrix parser (mathbridge/parser/matrices.py), Task 02B-2 step 3.

Expected matrices are worked out by hand in the comments, not produced by the code under test.
The compatibility section compares with the old matrix parser only on fixed, harmless inputs.
"""

from __future__ import annotations

import ast
import builtins
import json
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from types import MappingProxyType

import pytest
from sympy import Float, ImmutableMatrix, Matrix, Rational, Symbol, pi, sin, sqrt
from sympy.parsing import sympy_parser

from mathbridge.parser import matrices
from mathbridge.parser.limits import LimitExceededError, ParserLimits, UndefinedExpressionError
from mathbridge.parser.matrices import (
    MAX_MATRIX_LITERALS,
    MAX_MATRIX_POWER,
    MAX_NUMERIC_SIZE,
    MAX_SYMBOLIC_SIZE,
    MatrixDimensionError,
    SafeMatrixCommand,
    looks_like_matrix_input,
    parse_safe_matrix,
    parse_safe_matrix_command,
)
from mathbridge.parser.tokenizer import AmbiguousNotationError, MathSyntaxError

REPO_ROOT = Path(__file__).resolve().parents[1]
a, b, c, d, x, y = (Symbol(name) for name in "abcdxy")


def _numeric(rows: int, cols: int, start: int = 1) -> str:
    return "[" + ", ".join(
        "[" + ", ".join(str(start + r * cols + k) for k in range(cols)) + "]" for r in range(rows)
    ) + "]"


def _symbolic(rows: int, cols: int) -> str:
    return "[" + ", ".join("[" + ", ".join(["x"] * cols) + "]" for _ in range(rows)) + "]"


# ---------------------------------------------------------------------------
# Literals
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text, expected",
    [
        ("[[1, 2], [3, 4]]", [[1, 2], [3, 4]]),
        ("[1, 2; 3, 4]", [[1, 2], [3, 4]]),
        ("[[1,2],[3,4]]", [[1, 2], [3, 4]]),
        ("  [ [ 1 , 2 ] , [ 3 , 4 ] ]  ", [[1, 2], [3, 4]]),
        ("[[1, 2, 3]]", [[1, 2, 3]]),
        ("[1; 2; 3]", [[1], [2], [3]]),
        ("[[1], [2]]", [[1], [2]]),
        ("[[7]]", [[7]]),
        ("[[-1, -2.5], [1/2, 2^3]]", [[-1, Float("-2.5")], [Rational(1, 2), 8]]),
        ("[[max(1, 2), log(8, 2)], [min(3, 4), sqrt(4)]]", [[2, 3], [3, 2]]),
        ("[[a, b], [c, d]]", [[a, b], [c, d]]),
        ("[[2x, x^2], [sin(x), π]]", [[2 * x, x**2], [sin(x), pi]]),
        ("[[sqrt(2), 0], [0, 1]]", [[sqrt(2), 0], [0, 1]]),
        ("[[1.5, 2.25], [3.1, 4.7]]", [[Float("1.5"), Float("2.25")], [Float("3.1"), Float("4.7")]]),
        ("([[1, 2]])", [[1, 2]]),
    ],
)
def test_literals(text: str, expected) -> None:
    result = parse_safe_matrix_command(text)
    assert result.operation == "inspect"
    assert isinstance(result.matrix, ImmutableMatrix)
    assert result.matrix == ImmutableMatrix(expected)
    assert parse_safe_matrix(text) == ImmutableMatrix(expected)


def test_largest_allowed_sizes() -> None:
    assert parse_safe_matrix(_numeric(MAX_NUMERIC_SIZE, MAX_NUMERIC_SIZE)).shape == (8, 8)
    assert parse_safe_matrix(_numeric(1, MAX_NUMERIC_SIZE)).shape == (1, 8)
    assert parse_safe_matrix(_symbolic(MAX_SYMBOLIC_SIZE, MAX_SYMBOLIC_SIZE)).shape == (4, 4)
    # 8x8 with a symbolic entry is symbolic -> limited to 4x4
    assert parse_safe_matrix("[[x, 1, 2, 3], [4, 5, 6, 7]]").shape == (2, 4)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "word, operation",
    [
        ("det", "det"), ("determinant", "det"), ("determinant of", "det"), ("DET", "det"),
        ("inv", "inv"), ("inverse", "inv"), ("inverse of", "inv"),
        ("transpose", "transpose"), ("transpose of", "transpose"),
        ("rref", "rref"), ("rref of", "rref"), ("rank", "rank"), ("rank of", "rank"),
        ("trace", "trace"), ("trace of", "trace"),
        ("eigenvalues", "eigenvalues"), ("eigenvalues of", "eigenvalues"), ("eigen", "eigenvalues"),
        ("eigen of", "eigenvalues"), ("eigenvectors", "eigenvectors"), ("eigenvectors of", "eigenvectors"),
        ("Inverse  of", "inv"),
    ],
)
def test_command_words(word: str, operation: str) -> None:
    result = parse_safe_matrix_command(f"{word} [[4, 7], [2, 6]]")
    assert result == SafeMatrixCommand(operation, ImmutableMatrix([[4, 7], [2, 6]]))


@pytest.mark.parametrize("text", ["det[[1, 2], [3, 4]]", "det([[1, 2], [3, 4]])", "det [1, 2; 3, 4]"])
def test_command_spacing_variants(text: str) -> None:
    assert parse_safe_matrix_command(text) == SafeMatrixCommand("det", ImmutableMatrix([[1, 2], [3, 4]]))


def test_command_on_a_matrix_expression() -> None:
    # [[1,2],[3,4]] * [[0,1],[1,0]] = [[2,1],[4,3]]
    result = parse_safe_matrix_command("det [[1, 2], [3, 4]] * [[0, 1], [1, 0]]")
    assert result.operation == "det" and result.matrix == ImmutableMatrix([[2, 1], [4, 3]])


@pytest.mark.parametrize("word", ["det", "inv", "trace", "eigenvalues", "eigenvectors"])
def test_square_only_commands_reject_non_square(word: str) -> None:
    with pytest.raises(MatrixDimensionError, match="square"):
        parse_safe_matrix_command(f"{word} [[1, 2, 3], [4, 5, 6]]")


@pytest.mark.parametrize("word", ["transpose", "rref", "rank"])
def test_rectangular_commands_accept_non_square(word: str) -> None:
    assert parse_safe_matrix_command(f"{word} [[1, 2, 3], [4, 5, 6]]").matrix.shape == (2, 3)


@pytest.mark.parametrize("text", ["det", "det   ", "inverse of"])
def test_command_without_matrix(text: str) -> None:
    with pytest.raises(MathSyntaxError):
        parse_safe_matrix_command(text)


# ---------------------------------------------------------------------------
# Arithmetic
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text, expected",
    [
        # [[1,2],[3,4]]*[[2,0],[1,2]] = [[4,4],[10,8]]; + [[1,1],[1,1]] = [[5,5],[11,9]]
        ("[[1, 2], [3, 4]] * [[2, 0], [1, 2]] + [[1, 1], [1, 1]]", [[5, 5], [11, 9]]),
        ("[[1, 2], [3, 4]] - [[1, 1], [1, 1]]", [[0, 1], [2, 3]]),
        ("[[1, 1], [0, 1]]^3", [[1, 3], [0, 1]]),
        ("[[1, 1], [0, 1]]**3", [[1, 3], [0, 1]]),
        ("[[2, 5], [7, 3]]^0", [[1, 0], [0, 1]]),
        ("[[2, 5], [7, 3]]^1", [[2, 5], [7, 3]]),
        ("[[2, 0], [0, 3]]^(2)", [[4, 0], [0, 9]]),
        ("2 * [[1, 2], [3, 4]]", [[2, 4], [6, 8]]),
        ("[[1, 2], [3, 4]] * 2", [[2, 4], [6, 8]]),
        ("[[1, 2], [3, 4]] / 4", [[Rational(1, 4), Rational(1, 2)], [Rational(3, 4), 1]]),
        ("(1 + 1) * [[1, 2], [3, 4]] / 4", [[Rational(1, 2), 1], [Rational(3, 2), 2]]),
        ("-[[1, -2]]", [[-1, 2]]),
        ("[[1, 2], [3, 4]]^T + [[0, 0], [0, 0]]", [[1, 3], [2, 4]]),
        ("([[1, 2]] + [[3, 4]]) * [1; 1]", [[10]]),
        ("[1; 2; 3] * [[1, 2, 3]]", [[1, 2, 3], [2, 4, 6], [3, 6, 9]]),
        # [[1,2],[3,4]]^2 = [[7,10],[15,22]]
        ("x * [[1, 2], [3, 4]]^2", [[7 * x, 10 * x], [15 * x, 22 * x]]),
        ("[[a, b], [c, d]] * [[1, 0], [0, 1]]", [[a, b], [c, d]]),
        ("[[1.5, 0], [0, 2]] * 2", [[Float("3.0"), 0], [0, 4]]),
        ("[[x, 0], [0, y]]^2", [[x**2, 0], [0, y**2]]),
    ],
)
def test_arithmetic(text: str, expected) -> None:
    result = parse_safe_matrix_command(text)
    assert result.operation == "arithmetic"
    assert result.matrix == ImmutableMatrix(expected)


def test_bare_transpose_keeps_the_base_matrix() -> None:
    result = parse_safe_matrix_command("[[1, 2, 3], [4, 5, 6]]^T")
    assert result == SafeMatrixCommand("transpose", ImmutableMatrix([[1, 2, 3], [4, 5, 6]]))


@pytest.mark.parametrize(
    "text, error, message",
    [
        ("[[1, 2], [3, 4]] + 5", MatrixDimensionError, "scalar"),
        ("5 - [[1]]", MatrixDimensionError, "scalar"),
        ("[[1, 2]] + [[1], [2]]", MatrixDimensionError, "add"),
        ("[[1, 2]] - [[1, 2, 3]]", MatrixDimensionError, "subtract"),
        ("[[1, 2]] * [[1, 2]]", MatrixDimensionError, "multiply"),
        ("[[1, 2]]^2", MatrixDimensionError, "square"),
        ("[[1, 2]] / [[1, 2]]", MatrixDimensionError, "inv"),
        ("2 / [[1]]", MatrixDimensionError, "inv"),
        ("[[1, 2]] / 0", UndefinedExpressionError, "zero"),
        ("[[1, 2]] / (1 - 1)", UndefinedExpressionError, "zero"),
        ("[[1]]^-1", MathSyntaxError, "inv"),
        ("[[1]]^(1/2)", MathSyntaxError, "whole number"),
        ("[[1]]^x", MathSyntaxError, "whole number"),
        ("[[1]]^1.0", MathSyntaxError, "whole number"),
        ("2^[[1]]", MathSyntaxError, "exponent"),
        ("[[1]]^[[1]]", MathSyntaxError, "exponent"),
        ("sin([[1]])", MathSyntaxError, "Functions"),
        ("sqrt([[1]])", MathSyntaxError, "Functions"),
        ("[[1]]!", MathSyntaxError, "factorials"),
        ("2 * 3", MathSyntaxError, "No matrix"),
        ("[[1]] * 0 + 2", MatrixDimensionError, "scalar"),
        ("[[1]] - [[1]] - 1", MatrixDimensionError, "scalar"),
    ],
)
def test_invalid_arithmetic(text: str, error: type, message: str) -> None:
    with pytest.raises(error, match=message):
        parse_safe_matrix_command(text)


@pytest.mark.parametrize("text", ["2[[1, 2]]", "[[1, 2]][[1], [2]]", "x[[1]]", "[[1]] x", "[[1]](2)", "(2)[[1]]"])
def test_implicit_multiplication_with_a_matrix_is_rejected(text: str) -> None:
    with pytest.raises(MathSyntaxError):
        parse_safe_matrix_command(text)


def test_implicit_scalar_products_still_work() -> None:
    assert parse_safe_matrix("2x * [[1]]") == ImmutableMatrix([[2 * x]])


# ---------------------------------------------------------------------------
# Linear systems A * x = b
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text",
    [
        "solve [[2, 1], [1, 3]] * x = [5, 5]",
        "solve [[2, 1], [1, 3]] * x = [[5], [5]]",
        "solve [[2, 1], [1, 3]] * x = [5; 5]",
        "[[2, 1], [1, 3]] * x = [5, 5]",
        "solve [[2, 1], [1, 3]] x = [5, 5]",
        "solve [[2, 1], [1, 3]]x = [5, 5]",
        "SOLVE [2, 1; 1, 3]*x=[5,5]",
        "solve[[2, 1], [1, 3]] * x = [[1], [1]] * 5",
    ],
)
def test_linear_system(text: str) -> None:
    result = parse_safe_matrix_command(text)
    assert result == SafeMatrixCommand(
        "solve_linear", ImmutableMatrix([[2, 1], [1, 3]]), rhs=ImmutableMatrix([[5], [5]]), variable=x
    )


def test_linear_system_with_other_letter_and_symbols() -> None:
    result = parse_safe_matrix_command("solve [[a, 1], [1, a]] * v = [1, 2]")
    assert result.variable == Symbol("v") and result.matrix == ImmutableMatrix([[a, 1], [1, a]])
    assert result.rhs == ImmutableMatrix([[1], [2]])


def test_linear_system_rectangular_a() -> None:
    result = parse_safe_matrix_command("solve [[1, 2, 3], [4, 5, 6]] * x = [1, 2]")
    assert result.matrix.shape == (2, 3) and result.rhs.shape == (2, 1)


@pytest.mark.parametrize(
    "text, error",
    [
        ("solve [[2, 1], [1, 3]] * x = [5, 5, 5]", MatrixDimensionError),
        ("solve [[2, 1], [1, 3]] * x = [[5, 5]]", MatrixDimensionError),
        ("solve [[2, 1], [1, 3]] * x = [[5, 5], [1, 1]]", MatrixDimensionError),
        ("solve [[2, 1], [1, 3]] * x = 5", MathSyntaxError),
        ("solve [[2, 1], [1, 3]] * x = [5, 5] = [1, 1]", MathSyntaxError),
        ("solve [[2, 1], [1, 3]] * xy = [5, 5]", MathSyntaxError),
        ("solve [[2, 1], [1, 3]] * 2x = [5, 5]", MathSyntaxError),
        ("solve [[2, 1], [1, 3]] * x1 = [5, 5]", MathSyntaxError),
        ("solve [[2, 1], [1, 3]] * = [5, 5]", MathSyntaxError),
        ("solve [[2, 1], [1, 3]] * e = [5, 5]", MathSyntaxError),
        ("solve [[2, 1], [1, 3]] * I = [5, 5]", MathSyntaxError),
        ("solve 2 * x = [5]", MathSyntaxError),
        ("solve x = [5]", MathSyntaxError),
        ("solve [[x, 1], [1, 3]] * x = [5, 5]", AmbiguousNotationError),
        ("solve [[x1, 1], [1, 3]] * x = [5, 5]", AmbiguousNotationError),
        ("solve [[2, 1], [1, 3]] * x = [x2, 5]", AmbiguousNotationError),
        ("solve [[2, 1], [1, 3]] * * x = [5, 5]", MathSyntaxError),
        ("solve [[2, 1], [1, 3]] * x = ", MathSyntaxError),
    ],
)
def test_invalid_linear_system(text: str, error: type) -> None:
    with pytest.raises(error):
        parse_safe_matrix_command(text)


# ---------------------------------------------------------------------------
# Malformed and ambiguous literals
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text, error",
    [
        ("[[]]", MathSyntaxError),
        ("[]", MathSyntaxError),
        ("[[ ]]", MathSyntaxError),
        ("[[1, 2], []]", MathSyntaxError),
        ("[[1, , 2]]", MathSyntaxError),
        ("[[1, 2,]]", MathSyntaxError),
        ("[[, 1]]", MathSyntaxError),
        ("[[1, 2],]", MathSyntaxError),
        ("[[1, 2] [3, 4]]", MathSyntaxError),
        ("[[1, 2]; [3, 4]]", MathSyntaxError),
        ("[1, 2; 3, 4;]", MathSyntaxError),
        ("[;1]", MathSyntaxError),
        ("[[[1]]]", MathSyntaxError),
        ("[[1, [2]]]", MathSyntaxError),
        ("[[1, 2], 3]", MathSyntaxError),
        ("[[1, 2]", MathSyntaxError),
        ("[[1, 2]]]", MathSyntaxError),
        ("]", MathSyntaxError),
        ("[[1, (2]]", MathSyntaxError),
        ("[[1, 2)]]", MathSyntaxError),
        ("[1, 2]", MathSyntaxError),  # flat list: row or column? (only allowed as b in A*x = b)
        ("[[1, 2], [3]]", MatrixDimensionError),
        ("[1, 2; 3]", MatrixDimensionError),
        ("[[1 2], [3 4]]", MathSyntaxError),  # '1 2' is ambiguous in the safe parser
        ("[[1, 2]], [[3, 4]]", MathSyntaxError),
        ("[[x = 1]]", MathSyntaxError),
        ("[[oo]]", UndefinedExpressionError),
        ("[[-inf, 1]]", UndefinedExpressionError),
        ("[[1/0]]", UndefinedExpressionError),
        ("[[0^-1]]", UndefinedExpressionError),
        ("", MathSyntaxError),
        ("   ", MathSyntaxError),
    ],
)
def test_malformed_inputs(text: str, error: type) -> None:
    with pytest.raises(error):
        parse_safe_matrix_command(text)


def test_non_text_input() -> None:
    for value in (None, 5, b"[[1]]", ["[[1]]"]):
        with pytest.raises(MathSyntaxError):
            parse_safe_matrix_command(value)  # type: ignore[arg-type]
        with pytest.raises(MathSyntaxError):
            parse_safe_matrix(value)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Size and complexity limits
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text",
    [
        _numeric(MAX_NUMERIC_SIZE + 1, MAX_NUMERIC_SIZE + 1),
        _numeric(MAX_NUMERIC_SIZE + 1, 1),
        _numeric(1, MAX_NUMERIC_SIZE + 1),
        _symbolic(MAX_SYMBOLIC_SIZE + 1, MAX_SYMBOLIC_SIZE + 1),
        _symbolic(MAX_SYMBOLIC_SIZE + 1, 1),
        _symbolic(1, MAX_SYMBOLIC_SIZE + 1),
        "[[pi, 1, 2, 3, 4]]",  # pi is not a plain number -> symbolic limit
        "[[I, 1, 2, 3, 4]]",
        "[[sqrt(2), 1, 2, 3, 4]]",
    ],
)
def test_oversized_literals(text: str) -> None:
    with pytest.raises(LimitExceededError) as info:
        parse_safe_matrix_command(text)
    assert info.value.limit_name == "max_matrix_size"


def test_shape_is_checked_before_entries_are_parsed() -> None:
    # 9x9 of '1/0': the size error comes first, so no entry was parsed
    text = "[" + ", ".join("[" + ", ".join(["1/0"] * 9) + "]" for _ in range(9)) + "]"
    with pytest.raises(LimitExceededError):
        parse_safe_matrix_command(text)


@pytest.mark.parametrize(
    "text",
    [
        "x * " + _numeric(5, 5),  # numeric 5x5 times a symbol becomes a symbolic 5x5
        "[1; 1; 1; 1; 1] * [[x, x, x, x, x]]",
        _numeric(8, 1) + " * [[x, 1, 1, 1, 1, 1, 1, 1]]",
    ],
)
def test_symbolic_results_are_limited_before_computing(text: str) -> None:
    with pytest.raises(LimitExceededError) as info:
        parse_safe_matrix_command(text)
    assert info.value.limit_name == "max_matrix_size"


def test_numeric_results_up_to_eight() -> None:
    assert parse_safe_matrix(_numeric(8, 1) + " * " + _numeric(1, 8)).shape == (8, 8)


def test_power_limit() -> None:
    assert parse_safe_matrix(f"[[1, 1], [0, 1]]^{MAX_MATRIX_POWER}") == ImmutableMatrix([[1, 10], [0, 1]])
    with pytest.raises(LimitExceededError) as info:
        parse_safe_matrix(f"[[1, 1], [0, 1]]^{MAX_MATRIX_POWER + 1}")
    assert info.value.limit_name == "max_matrix_power"
    with pytest.raises(LimitExceededError):
        parse_safe_matrix("[[1]]^100000000000000000000")


def test_literal_count_limit() -> None:
    allowed = " + ".join(["[[1]]"] * MAX_MATRIX_LITERALS)
    assert parse_safe_matrix(allowed) == ImmutableMatrix([[MAX_MATRIX_LITERALS]])
    with pytest.raises(LimitExceededError) as info:
        parse_safe_matrix(allowed + " + [[1]]")
    assert info.value.limit_name == "max_matrix_literals"


@pytest.mark.parametrize(
    "text, limit_name",
    [
        # entries of 101 digits: A^10 would have about 1001 digits (> 1000)
        ("[[10^100, 1], [1, 10^100]]^10", "max_result_digits"),
        ("[[10^100, 1], [1, 10^100]]^5 * [[10^100, 1], [1, 10^100]]^6", "max_result_digits"),
        ("(10^100)^9 * [[(10^100)^2]]", "max_result_digits"),  # 10^1100
        ("[[1/(10^99), 1/3], [1/7, 1]]^10", "max_result_digits"),
        ("[[x^50]]^3", "max_exponent"),
        ("[[x^60]] * [[x^60]]", "max_exponent"),
        ("[[1e-600]] * [[1e-600]]", "max_result_digits"),
        (_symbolic(4, 4) + "^4", "max_matrix_complexity"),
        ("[[x + y, x - y], [x*y, x/y]]^8", "max_matrix_complexity"),
    ],
)
def test_aggregate_complexity_limits(text: str, limit_name: str) -> None:
    with pytest.raises(LimitExceededError) as info:
        parse_safe_matrix_command(text)
    assert info.value.limit_name == limit_name


def test_complexity_limits_allow_ordinary_inputs() -> None:
    assert parse_safe_matrix(_symbolic(4, 4) + "^3").shape == (4, 4)
    assert parse_safe_matrix("[[x^20]]^5") == ImmutableMatrix([[x**100]])
    # 50-digit entries: (10^49)^10 has 491 digits
    assert parse_safe_matrix("[[10^49]]^10") == ImmutableMatrix([[10**490]])
    # (10^99)^10 has 991 digits: still within the 1000-digit limit
    assert parse_safe_matrix("[[10^99]]^10") == ImmutableMatrix([[10**990]])


def test_custom_parser_limits_are_applied() -> None:
    small = ParserLimits(max_input_length=20)
    with pytest.raises(LimitExceededError):
        parse_safe_matrix_command("[[1, 2], [3, 4]] * [[1, 2], [3, 4]]", small)
    tight = ParserLimits(max_result_digits=20)
    with pytest.raises(LimitExceededError):
        parse_safe_matrix("[[10^9]]^3", tight)
    with pytest.raises(TypeError):
        parse_safe_matrix_command("[[1]]", limits="fast")  # type: ignore[arg-type]


def test_input_length_limit() -> None:
    with pytest.raises(LimitExceededError):
        parse_safe_matrix_command("[[" + "1+" * 600 + "1]]")


# ---------------------------------------------------------------------------
# Compatibility with the old matrix parser (fixed, harmless inputs)
# ---------------------------------------------------------------------------

_COMPATIBLE = [
    "[[1, 2], [3, 4]]",
    "det [[1, 2], [3, 4]]",
    "det [2, 1, 0; 1, 3, 1; 0, 1, 2]",
    "det [[a, b], [c, d]]",
    "inv [[4, 7], [2, 6]]",
    "inv [[1, 2], [2, 4]]",
    "inv [[1.5, 2.25], [3.1, 4.7]]",
    "transpose [[1, 2, 3], [4, 5, 6]]",
    "[[1, 2, 3], [4, 5, 6]]^T",
    "rref [[1, 2, 3], [2, 4, 6]]",
    "rank [1, 2; 2, 4]",
    "trace [[5, 1], [2, 9]]",
    "eigenvalues [[2, 1], [1, 2]]",
    "eigenvectors [[2, 1], [1, 2]]",
    "eigenvalues [[123.134,134.12434],[124451234.43,64465.5445]]",
    "[[1, 2], [3, 4]] * [[2, 0], [1, 2]] + [[1, 1], [1, 1]]",
    "[[1, 1], [0, 1]]^3",
    "solve [[2, 1], [1, 3]] * x = [5, 5]",
    "solve [[2, 1], [1, 3]] * x = [[5], [5]]",
    "solve [[2.5, 1.2], [1.1, 3.4]] * x = [[5.5], [4.2]]",
    "2 * [[1, 2], [3, 4]]",
    "[[1, 2], [3, 4]] - [[4, 3], [2, 1]]",
    "determinant of [[3, 1], [2, 5]]",
    "eigen [[4, 1], [2, 3]]",
    "[[sin(x), cos(x)], [x^2, e]]",
]


@pytest.mark.parametrize("text", _COMPATIBLE)
def test_same_result_as_old_parser(text: str) -> None:
    from mathbridge.parser.matrix_parser import parse_matrix_command

    old_op, old_matrix, old_rhs = parse_matrix_command(text)
    new = parse_safe_matrix_command(text)
    assert new.operation == old_op
    assert Matrix(new.matrix) == old_matrix
    if old_rhs is None:
        assert new.rhs is None and new.variable is None
    else:
        assert (new.variable, Matrix(new.rhs)) == (old_rhs[0], old_rhs[1])


@pytest.mark.parametrize("text", ["[[1, 2], [3, 4]] + 5", "det [[]]", "rref [[]]"])
def test_rejected_like_old_parser(text: str) -> None:
    from mathbridge.parser.matrix_parser import parse_matrix_command

    with pytest.raises(ValueError):
        parse_matrix_command(text)
    with pytest.raises(ValueError):
        parse_safe_matrix_command(text)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("[[1, 2], [3, 4]]", True), ("det [[1]]", True), ("[1, 2; 3, 4]", True), ("DET [[1]]", True),
        ("rank [1; 2]", True), ("x^2 + 1", False), ("solve x + 1 = 0", False), ("determined", False),
        ("detx", False), (None, False),
    ],
)
def test_looks_like_matrix_input(text, expected: bool) -> None:
    assert looks_like_matrix_input(text) is expected


# ---------------------------------------------------------------------------
# Security
# ---------------------------------------------------------------------------

CANARY = "MATRIX_PAYLOAD_RAN"
_PAYLOADS = [
    f"[[__import__('builtins').print({CANARY!r})]]",
    f"det [[eval('print({CANARY!r})')]]",
    f"[[exec('print({CANARY!r})'), 1]]",
    "[[().__class__.__bases__[0].__subclasses__()]]",
    "[[1, 2]].T",
    "[[1, 2]].inv()",
    "Matrix([[1, 2]])",
    "det Matrix([[1, 2], [3, 4]])",
    "[[lambda: 1]]",
    "[[x.evalf()]]",
    "[[1]] if 1 else [[2]]",
    "[[1]]; import os",
    "[[1]] @ [[1]]",
    "[[1]][0]",
    "[[1, 2]][0, 1]",
    "[[Symbol('x')]]",
    "[[S('1')]]",
    "[[sympify('1')]]",
    "[[open('/etc/passwd')]]",
    "[[\"1\"]]",
    "[['1']]",
    "[[1]]\n[[2]]",
    "[[1]] # comment",
    "[[{1}]]",
    "[[1:2]]",
    "solve [[2, 1], [1, 3]] * x = __import__('os')",
    "[[2, 1], [1, 3]] * x == [5, 5]",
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
        parse_safe_matrix_command(payload)
    assert CANARY not in capsys.readouterr().out


@pytest.mark.parametrize("text", _COMPATIBLE + ["x * [[1, 2], [3, 4]]^2 / 2"])
def test_valid_input_never_uses_dynamic_evaluation(text: str, forbid_dynamic_evaluation) -> None:
    parse_safe_matrix_command(text)


_FORBIDDEN_CALLS = {
    "eval", "exec", "__import__", "getattr", "setattr", "delattr", "globals", "locals", "vars", "open",
    "input", "sympify", "parse_expr", "S", "lambdify", "srepr", "compile",
}
_ALLOWED_IMPORTS = {
    "__future__", "dataclasses", "math", "re", "types", "sympy", "mathbridge.parser",
    "mathbridge.parser.builder", "mathbridge.parser.limits", "mathbridge.parser.tokenizer",
}


def test_source_has_no_dynamic_evaluation_or_old_parser() -> None:
    tree = ast.parse(Path(matrices.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", None)
            if name == "compile":
                assert isinstance(node.func, ast.Attribute) and node.func.value.id == "re"
                continue
            assert name not in _FORBIDDEN_CALLS, f"calls {name}() at line {node.lineno}"
        if isinstance(node, ast.Import):
            assert all(alias.name in _ALLOWED_IMPORTS for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert node.module in _ALLOWED_IMPORTS, node.module
            assert all(alias.name != "*" for alias in node.names)
        if isinstance(node, ast.Name):
            assert node.id not in {"parse_expr", "parse_matrix_expr", "parse_matrix_command", "Matrix"}


def test_module_constants_are_immutable() -> None:
    for name in dir(matrices):
        if name.isupper():
            value = getattr(matrices, name)
            assert isinstance(value, (int, float, str, frozenset, MappingProxyType, ParserLimits, re.Pattern)), name


def test_results_are_immutable_and_independent() -> None:
    first = parse_safe_matrix_command("[[1, 2], [3, 4]]")
    with pytest.raises(Exception):
        first.operation = "det"  # type: ignore[misc]
    with pytest.raises(TypeError):
        first.matrix[0, 0] = 99  # type: ignore[index]
    second = parse_safe_matrix_command("[[1, 2], [3, 4]]")
    assert second == first and second.matrix[0, 0] == 1
    with pytest.raises(ValueError):
        parse_safe_matrix_command("[[1, 2]] + [[1]]")
    assert parse_safe_matrix_command("[[1, 2], [3, 4]]") == first  # an error leaves no state behind


def test_user_names_cannot_collide_with_placeholders() -> None:
    # placeholders are named with primes; the tokenizer rejects primes in user input
    for text in ["M' * [[1]]", "[[1]] + M'", "[[M']]"]:
        with pytest.raises(MathSyntaxError):
            parse_safe_matrix_command(text)
    # a user symbol named M is an ordinary scalar
    assert parse_safe_matrix("M * [[1, 2]]") == ImmutableMatrix([[Symbol("M"), 2 * Symbol("M")]])


# Potentially slow inputs run in a separate process with a timeout and CPU limit.
_RUNNER = textwrap.dedent(
    """
    import json, resource, sys, time
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_SECONDS, CPU_SECONDS))
    sys.path.insert(0, REPO_ROOT)
    from mathbridge.parser.matrices import parse_safe_matrix_command
    results = []
    for text in json.loads(sys.stdin.read()):
        start = time.perf_counter()
        try:
            parse_safe_matrix_command(text)
            outcome = "ok"
        except ValueError as exc:
            outcome = type(exc).__name__
        except Exception as exc:
            outcome = "UNEXPECTED " + type(exc).__name__
        results.append([text, outcome, time.perf_counter() - start])
    print(json.dumps(results))
    """
)

_HEAVY = [
    "[[9^9^9]]",
    "[[10^100, 10^100], [10^100, 10^100]]^10",
    _numeric(8, 8, start=10**10) + "^10",
    _numeric(8, 8, start=10**10) + "^9 * " + _numeric(1, 1),
    "[[x + y, x - y], [x*y, x/y]]^10",
    _symbolic(4, 4) + "^10",
    "[[x^99]]^10",
    "[[" + "(" * 40 + "1" + ")" * 40 + "]]",
    "[[1]]" + "^1" * 100,
    " * ".join([_numeric(2, 2)] * MAX_MATRIX_LITERALS),
    "det " + _numeric(8, 8, start=10**10),
    "det " + _numeric(8, 8, start=10**45),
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
        pytest.fail("Matrix parser did not finish in time (possible resource-limit bypass)")
    assert completed.returncode == 0, completed.stderr[-2000:]
    for text, outcome, seconds in json.loads(completed.stdout):
        assert not outcome.startswith("UNEXPECTED"), (text[:60], outcome)
        assert seconds < 2.0, (text[:60], seconds)
    outcomes = {text: outcome for text, outcome, _ in json.loads(completed.stdout)}
    assert outcomes["[[9^9^9]]"] == "LimitExceededError"
    assert outcomes["[[10^100, 10^100], [10^100, 10^100]]^10"] == "LimitExceededError"
    assert outcomes["det " + _numeric(8, 8, start=10**10)] == "ok"  # parsing only; det runs in the solver
    assert outcomes["det " + _numeric(8, 8, start=10**45)] == "LimitExceededError"  # > 1000 characters


# ---------------------------------------------------------------------------
# Step 3 review checks (regression tests)
# ---------------------------------------------------------------------------

# 1. Global limits cannot be bypassed by parsing entries separately

def test_entry_tokens_count_against_the_global_token_limit() -> None:
    # regression: 32 entries of 13 tokens (416 in total) used to pass, each entry being under 300
    row = "[" + ", ".join(["1+1+1+1+1+1+1"] * 4) + "]"
    with pytest.raises(LimitExceededError) as info:
        parse_safe_matrix_command("[" + ", ".join([row] * 8) + "]")
    assert info.value.limit_name == "max_tokens"


def test_token_budget_is_shared_by_all_parts_of_one_input() -> None:
    limits = ParserLimits(max_tokens=10)
    assert parse_safe_matrix("[[1+1, 1+1]]", limits) == ImmutableMatrix([[2, 2]])  # 6 tokens + 1 outside
    for text in [
        "[[1+1+1, 1+1+1], [1, 1]]",  # 12 tokens in entries
        "[[1+1, 1+1]] + [[1+1, 1+1]]",  # 12 in entries + 3 outside
        "solve [[1+1, 1], [1, 1+1]] * x = [1+1+1, 1+1+1]",  # A and b share the budget
        "det [[1, 1, 1], [1, 1, 1], [1, 1, 1]] * 2 * 2 * 2",  # 9 in entries + 6 outside
    ]:
        with pytest.raises(LimitExceededError) as info:
            parse_safe_matrix_command(text, limits)
        assert info.value.limit_name == "max_tokens"


def test_token_budget_allows_full_size_numeric_matrices() -> None:
    entries = ["-1/3"] * 8  # 4 tokens each: 256 tokens in an 8x8 matrix
    text = "[" + ", ".join("[" + ", ".join(entries) + "]" for _ in range(8)) + "]"
    assert parse_safe_matrix(text) == ImmutableMatrix([[Rational(-1, 3)] * 8] * 8)


def test_budget_is_per_input_not_shared() -> None:
    row = "[" + ", ".join(["1+1+1+1+1"] * 4) + "]"
    text = "[" + ", ".join([row] * 4) + "]"  # 16 * 9 = 144 tokens
    for _ in range(5):  # would exceed 300 after 3 calls if the budget were shared
        assert parse_safe_matrix_command(text).matrix == ImmutableMatrix([[5] * 4] * 4)


def test_depth_of_entries_and_outer_text_do_not_stack() -> None:
    entry = "(" * 20 + "1" + ")" * 20
    text = "(" * 20 + f"[[{entry}]]" + ")" * 20
    assert parse_safe_matrix(text) == ImmutableMatrix([[1]])


def test_common_denominator_of_a_literal_is_bounded() -> None:
    # 16 different 100-digit denominators: their common denominator could have ~1600 digits
    entries = [f"1/(10^99+{k})" for k in range(1, 17)]
    text = "[" + ", ".join("[" + ", ".join(entries[r * 4:(r + 1) * 4]) + "]" for r in range(4)) + "]"
    with pytest.raises(LimitExceededError) as info:
        parse_safe_matrix_command(text)
    assert info.value.limit_name == "max_result_digits"
    assert parse_safe_matrix("[[1/3, 1/7], [1/11, 1/13]]").shape == (2, 2)


# 2. Pre-operation guards: rejected operations are never computed

@pytest.fixture
def count_matrix_products(monkeypatch):
    calls = []
    original = ImmutableMatrix.__mul__

    def counting(self, other):
        calls.append((self.shape, getattr(other, "shape", None)))
        return original(self, other)

    monkeypatch.setattr(ImmutableMatrix, "__mul__", counting)
    return calls


def test_power_is_rejected_before_any_multiplication(count_matrix_products) -> None:
    with pytest.raises(LimitExceededError):
        parse_safe_matrix_command("[[10^100, 1], [1, 10^100]]^10")
    assert count_matrix_products == []
    with pytest.raises(LimitExceededError):
        parse_safe_matrix_command(_symbolic(4, 4) + "^10")
    assert count_matrix_products == []


def test_product_is_rejected_before_it_is_computed(count_matrix_products) -> None:
    # A^5 (4 products) and A^6 (5 products) are fine; A^5 * A^6 (~1100 digits) is never computed
    with pytest.raises(LimitExceededError):
        parse_safe_matrix_command("[[10^100, 1], [1, 10^100]]^5 * [[10^100, 1], [1, 10^100]]^6")
    assert len(count_matrix_products) == 9


def test_scalar_times_matrix_is_rejected_before_it_is_computed(count_matrix_products) -> None:
    with pytest.raises(LimitExceededError):
        parse_safe_matrix_command("(10^100)^9 * [[(10^100)^2]]")
    with pytest.raises(LimitExceededError):
        parse_safe_matrix_command("[[x^60]] * x^60")
    assert count_matrix_products == []


def test_scalar_division_guards(count_matrix_products) -> None:
    # A / s is A * (1/s): the reciprocal of a checked scalar has the same digits (q/p), and the
    # product is checked before it is computed
    tiny = "(1/((10^100)^9 * 10^99))"  # 1/10^999
    assert parse_safe_matrix(f"[[1, 2]] / {tiny}") == ImmutableMatrix([[10**999, 2 * 10**999]])
    count_matrix_products.clear()
    with pytest.raises(LimitExceededError):
        parse_safe_matrix_command(f"[[10^2]] / {tiny}")  # 10^1001
    with pytest.raises(LimitExceededError):
        parse_safe_matrix_command("[[x^60]] / x^-60")
    assert count_matrix_products == []
    assert parse_safe_matrix("[[2, 4]] / x") == ImmutableMatrix([[2 / x, 4 / x]])


def test_intermediate_growth_stops_at_the_first_step_over_the_limit(count_matrix_products) -> None:
    factor = "[[x + 1, x - 1], [x*y, y + 2]]"
    with pytest.raises(LimitExceededError) as info:
        parse_safe_matrix_command(" * ".join([factor] * MAX_MATRIX_LITERALS))
    assert info.value.limit_name == "max_matrix_complexity"
    assert 0 < len(count_matrix_products) < MAX_MATRIX_LITERALS - 1  # stopped before the last product
    with pytest.raises(LimitExceededError):
        parse_safe_matrix_command("[[x^60]] * [[x^30]] * [[x^20]]")  # x^110


# 3. Placeholders cannot collide with user input

@pytest.mark.parametrize(
    "text",
    ["M' * [[1]]", "[[1]] + M''", "[[M']]", "M′ * [[1]]", "M″ * [[1]]", "Mʹ * [[1]]", "[[1]] * M'''''''''''"],
)
def test_placeholder_names_cannot_be_typed(text: str) -> None:
    with pytest.raises(MathSyntaxError):
        parse_safe_matrix_command(text)


@pytest.mark.parametrize("text", ["M * [[1, M]]", "[[M, M1], [M_1, m]] * 2", "solve [[M, 1], [1, 2]] * x = [M, 1]"])
def test_placeholders_never_leak_into_results(text: str) -> None:
    result = parse_safe_matrix_command(text)
    symbols = result.matrix.free_symbols | (result.rhs.free_symbols if result.rhs is not None else set())
    assert symbols and all("'" not in symbol.name for symbol in symbols)


# 4. Controlled errors

@pytest.mark.parametrize("text", ["inv [[1, 2], [2, 4]]", "det [[0, 0], [0, 0]]", "solve [[1, 2], [2, 4]] * x = [1, 1]"])
def test_singular_matrices_are_parsed_not_solved(text: str) -> None:
    # singularity is a solver result (controlled ValueError in matrix_solver); the parser only parses
    assert parse_safe_matrix_command(text).matrix.shape == (2, 2)


@pytest.mark.parametrize(
    "text",
    ["[[1, 2]] / 0", "[[1, 2]] / 0.0", "[[1]] / (x - x)", "[[1]] / (0*x)", "[[1, 2]] / (2 - 2)",
     "[[1/(1 - 1)]]", "[[0^-1]]", "[[1]] * (1/0)", "solve [[1]] * x = [1/0]", "det [[1, 1/0]]"],
)
def test_division_by_zero_is_a_controlled_error(text: str) -> None:
    with pytest.raises(UndefinedExpressionError):
        parse_safe_matrix_command(text)


@pytest.mark.parametrize(
    "text", ["[[1, 2]] * [1; 2; 3]", "[[1], [2]] + [[1, 2]]", "[[1, 2], [3, 4]]^T * [[1, 2, 3]]", "trace [1; 2]"]
)
def test_dimension_errors_are_controlled(text: str) -> None:
    with pytest.raises(MatrixDimensionError):
        parse_safe_matrix_command(text)


def test_random_inputs_only_raise_value_errors() -> None:
    import random

    rng = random.Random(20261216)
    alphabet = list("[]();,=*+-/^T0123x. ") + ["det ", "solve ", "inv ", "1/0", "[[", "]]", "^T", "^10"]
    for _ in range(3000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 30)))
        try:
            result = parse_safe_matrix_command(text)
        except ValueError:
            continue
        assert isinstance(result, SafeMatrixCommand) and isinstance(result.matrix, ImmutableMatrix), text


# 5. No expensive solver operation runs during parsing

_SOLVER_METHODS = (
    "det", "inv", "inverse_ADJ", "inverse_GE", "inverse_LU", "rref", "rank", "eigenvals", "eigenvects",
    "charpoly", "jordan_form", "diagonalize", "nullspace", "LUsolve", "gauss_jordan_solve", "pinv",
    "simplify", "expand", "pow", "__pow__", "exp", "log",
)


@pytest.mark.parametrize(
    "text",
    _COMPATIBLE + ["inv [[1, 2], [2, 4]]", "[[x, 1], [1, x]]^3", "solve [[a, b], [c, d]] * x = [1, 2]",
                   "eigenvectors [[x, 1], [1, x]]^2 / 2"],
)
def test_parsing_runs_no_solver_operation(text: str, monkeypatch) -> None:
    def _boom(*args, **kwargs):
        raise AssertionError("a solver operation ran during parsing")

    for cls in (ImmutableMatrix, Matrix):
        for name in _SOLVER_METHODS:
            monkeypatch.setattr(cls, name, _boom)
    parse_safe_matrix_command(text)


def test_source_calls_no_solver_operation() -> None:
    tree = ast.parse(Path(matrices.__file__).read_text(encoding="utf-8"))
    forbidden = set(_SOLVER_METHODS) | {"solve", "linsolve", "factor", "nsimplify", "eigenvals", "evalf"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", None)
            assert name not in forbidden, f"calls {name}() at line {node.lineno}"
