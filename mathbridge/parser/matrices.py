"""Safe matrix parser: matrix literals, matrix commands, matrix arithmetic and A*x = b.

Supported input (the syntax of the old matrix_parser.py, where it is safe):

    [[1, 2], [3, 4]]          nested rows          [1, 2; 3, 4]       semicolon rows
    det / determinant (of) / inv / inverse (of) / transpose (of) / rref (of) / rank (of) /
    trace (of) / eigenvalues (of) / eigen (of) / eigenvectors (of)  <matrix expression>
    A + B, A - B, A * B, c * A, A * c, A / c, -A, A^n (0 <= n <= 10), A^T, ( ... )
    [solve] <matrix expression> [*] x = b      b: column matrix, [5, 5] or a matrix expression

How it works: every bracketed literal is cut out of the text and its entries are parsed one by
one by the safe scalar pipeline (tokenizer, grammar, size checks, builder). All entries and the text
around the literals share one ParserLimits.max_tokens budget per input. The text around the literals is
tokenized by the safe tokenizer, each literal becomes one placeholder SYMBOL token whose name
contains primes (the tokenizer never produces primes, so user names cannot collide), and the
safe grammar parses the result. The AST is then evaluated here with an allowlist of matrix
operations; placeholder-free sub-trees are scalars and go through the safe builder.

Before every matrix operation the size of the result is estimated from the operands (number
digits, exponents, expression nodes, dimensions) and checked against the limits below; the real
result is checked again afterwards. Nothing is evaluated, exec'd or parsed with parse_expr.

Standalone: the application still uses matrix_parser.py (Task 02B-2, step 3).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from types import MappingProxyType

from sympy import Expr, Float, ImmutableMatrix, Integer, Symbol, nan, oo, preorder_traversal, zoo

from mathbridge.parser import grammar as g
from mathbridge.parser.builder import build
from mathbridge.parser.limits import (
    DEFAULT_LIMITS,
    LimitExceededError,
    ParserLimits,
    UndefinedExpressionError,
    check_constant_sizes,
    check_input_length,
    check_token_count,
    check_limits_object,
)
from mathbridge.parser.tokenizer import (
    CONSTANT_NAMES,
    END,
    SYMBOL,
    AmbiguousNotationError,
    MathSyntaxError,
    Token,
    tokenize,
)

# Provisional limits (need team approval), on top of ParserLimits.
MAX_NUMERIC_SIZE = 8  # rows and columns of a matrix whose entries are all numbers
MAX_SYMBOLIC_SIZE = 4  # rows and columns of any other matrix (symbols, pi, sqrt(2), I, ...)
MAX_MATRIX_LITERALS = 10  # bracketed matrices in one input
MAX_MATRIX_POWER = 10  # A^n with 0 <= n <= 10
MAX_ENTRY_NODES = 500  # expression-tree nodes in one symbolic entry
MAX_MATRIX_NODES = 4000  # expression-tree nodes in all entries of one symbolic matrix

MATRIX_OPERATIONS = frozenset({
    "det", "inv", "transpose", "rref", "rank", "trace", "eigenvalues", "eigenvectors",
    "solve_linear", "arithmetic", "inspect",
})
_SQUARE_OPERATIONS = MappingProxyType({
    "det": "Determinant", "inv": "Matrix inverse", "trace": "Matrix trace",
    "eigenvalues": "Eigenvalues", "eigenvectors": "Eigenvectors",
})

# Command words (case-insensitive), longest alternatives first; '[', '(', a space or the end follows.
_COMMAND_RE = re.compile(
    r"(determinant[ \t]+of|determinant|det|inverse[ \t]+of|inverse|inv|transpose[ \t]+of|transpose"
    r"|rref[ \t]+of|rref|rank[ \t]+of|rank|trace[ \t]+of|trace|eigenvalues[ \t]+of|eigenvalues"
    r"|eigenvectors[ \t]+of|eigenvectors|eigen[ \t]+of|eigen)(?=[ \t\[(]|$)",
    re.IGNORECASE,
)
_COMMAND_OPERATION = MappingProxyType({
    "det": "det", "determinant": "det", "determinant of": "det",
    "inv": "inv", "inverse": "inv", "inverse of": "inv",
    "transpose": "transpose", "transpose of": "transpose",
    "rref": "rref", "rref of": "rref", "rank": "rank", "rank of": "rank",
    "trace": "trace", "trace of": "trace",
    "eigenvalues": "eigenvalues", "eigenvalues of": "eigenvalues", "eigen": "eigenvalues", "eigen of": "eigenvalues",
    "eigenvectors": "eigenvectors", "eigenvectors of": "eigenvectors",
})
_SOLVE_RE = re.compile(r"solve(?:[ \t]+|(?=\[))", re.IGNORECASE)
_PLACEHOLDER_BASE = "M"  # placeholder i is "M" followed by i + 1 primes
_TRANSPOSE = "T"
_LOG10_2 = math.log10(2)


class MatrixDimensionError(ValueError):
    """Raised when matrix shapes do not fit an operation (A + B with different shapes, det of 2x3, ...)."""


@dataclass(frozen=True, slots=True)
class SafeMatrixCommand:
    """A parsed matrix input. ImmutableMatrix and tuples keep the result immutable."""

    operation: str  # one of MATRIX_OPERATIONS
    matrix: ImmutableMatrix  # the operand (for "arithmetic" the evaluated result)
    rhs: ImmutableMatrix | None = None  # solve_linear: column vector b
    variable: Symbol | None = None  # solve_linear: name of the unknown vector (unknowns x1, x2, ...)


def looks_like_matrix_input(text: str) -> bool:
    """True when the input should go to the matrix parser: a '[' or a leading matrix command word."""
    if not isinstance(text, str):
        return False
    text = str.__str__(text)
    return "[" in text or _COMMAND_RE.match(text.strip()) is not None


# ---------------------------------------------------------------------------
# Size bounds (estimated before an operation, measured on real values after it)
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class _Bound:
    """Upper bounds for the entries of a matrix or scalar.

    Every rational number in an entry is k / den with |k / den| <= 10^mag, so its numerator and
    denominator have at most mag + den digits. exp bounds |numeric exponents| (x^exp), nodes the
    expression-tree size of one entry. symbolic: some entry is not a plain number.
    """

    den: float = 0.0  # log10 of a common denominator (sum of log10 of the distinct denominators)
    mag: float = 0.0  # log10 of the largest absolute number (0 if all are below 1)
    exp: float = 0.0
    nodes: int = 1
    symbolic: bool = False


def _log10_int(value: int) -> float:
    return abs(value).bit_length() * _LOG10_2  # upper bound, no big-number arithmetic


def _measure(entries) -> _Bound:
    denominators: set[int] = set()
    mag = exp = 0.0
    nodes = 0
    symbolic = False
    for entry in entries:
        if not entry.is_Number:
            symbolic = True
        count = 0
        for node in preorder_traversal(entry):
            count += 1
            if node.is_Rational:
                if node.q != 1:
                    denominators.add(int(node.q))
                mag = max(mag, _log10_int(int(node.p)))
            elif node.is_Float and node.is_finite:
                mag = max(mag, _log10_int(int(abs(node))))
            elif node.is_Pow and node.exp.is_Number and node.exp.is_finite:
                exp = max(exp, float(abs(node.exp)))
        nodes = max(nodes, count)
    den = sum(_log10_int(q) for q in denominators)
    return _Bound(den, mag, exp, nodes, symbolic)


def _check(bound: _Bound, rows: int, cols: int, limits: ParserLimits) -> None:
    size = MAX_SYMBOLIC_SIZE if bound.symbolic else MAX_NUMERIC_SIZE
    if rows > size or cols > size:
        kind = "symbolic" if bound.symbolic else "numeric"
        raise LimitExceededError(
            "max_matrix_size", f"A {kind} matrix can be at most {size}×{size} (this one would be {rows}×{cols})."
        )
    if bound.mag + bound.den > limits.max_result_digits + 1:  # +1: log10 bounds of numbers the builder allowed
        raise LimitExceededError(
            "max_result_digits",
            f"A number in this matrix calculation could have more than {limits.max_result_digits} digits.",
        )
    if bound.exp > limits.max_exponent:
        raise LimitExceededError("max_exponent", f"Exponent is too large (limit is {limits.max_exponent}).")
    if bound.symbolic and (bound.nodes > MAX_ENTRY_NODES or bound.nodes * rows * cols > MAX_MATRIX_NODES):
        raise LimitExceededError("max_matrix_complexity", "The entries of this matrix would be too complicated.")


def _check_entries(entries, limits: ParserLimits) -> None:
    """Checks on real entries that the bounds do not cover: finiteness and tiny floats."""
    small = Float(f"1e-{limits.max_result_digits}")
    for entry in entries:
        if entry.has(oo, -oo, zoo, nan):
            raise UndefinedExpressionError("Matrix entries must be finite numbers or expressions.")
        for node in preorder_traversal(entry):
            if node.is_Float and not node.is_zero and abs(node) <= small:
                raise LimitExceededError(
                    "max_result_digits", f"A number in this matrix would have more than {limits.max_result_digits} digits."
                )


# ---------------------------------------------------------------------------
# Values: a matrix or a scalar, with its measured bound
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class _Value:
    bound: _Bound
    matrix: ImmutableMatrix | None = None
    scalar: Expr | None = None


def _matrix_value(matrix: ImmutableMatrix, limits: ParserLimits) -> _Value:
    _check_entries(matrix, limits)
    bound = _measure(matrix)
    _check(bound, matrix.rows, matrix.cols, limits)
    return _Value(bound, matrix=matrix)


def _scalar_value(value: Expr, limits: ParserLimits) -> _Value:
    _check_entries((value,), limits)
    bound = _measure((value,))
    _check(bound, 1, 1, limits)
    return _Value(bound, scalar=value)


def _compute(operation, *operands):
    """Run one SymPy operation; library errors become one stable ValueError."""
    try:
        return operation(*operands)
    except (LimitExceededError, MathSyntaxError, MatrixDimensionError, UndefinedExpressionError):
        raise
    except (TypeError, ArithmeticError, ValueError) as exc:
        raise UndefinedExpressionError("This matrix expression is undefined or not supported.") from exc


def _add_bound(a: _Bound, b: _Bound) -> _Bound:
    return _Bound(a.den + b.den, max(a.mag, b.mag) + _LOG10_2, max(a.exp, b.exp), a.nodes + b.nodes + 1,
                  a.symbolic or b.symbolic)


def _mul_bound(a: _Bound, b: _Bound, inner: int) -> _Bound:
    return _Bound(a.den + b.den, a.mag + b.mag + math.log10(inner), a.exp + b.exp,
                  inner * (a.nodes + b.nodes + 1) + 1, a.symbolic or b.symbolic)


def _add(left: _Value, right: _Value, operator: str, limits: ParserLimits) -> _Value:
    if left.matrix is None and right.matrix is None:
        _check(_add_bound(left.bound, right.bound), 1, 1, limits)
        return _scalar_value(_compute(lambda a, b: a + b if operator == "+" else a - b, left.scalar, right.scalar), limits)
    if left.matrix is None or right.matrix is None:
        raise MatrixDimensionError(
            "A scalar cannot be added to or subtracted from a matrix (scalars can only multiply a matrix)."
        )
    a, b = left.matrix, right.matrix
    if a.shape != b.shape:
        raise MatrixDimensionError(
            f"Cannot {'add' if operator == '+' else 'subtract'} a {a.rows}×{a.cols} and a {b.rows}×{b.cols} matrix."
        )
    _check(_add_bound(left.bound, right.bound), a.rows, a.cols, limits)
    return _matrix_value(_compute(lambda x, y: x + y if operator == "+" else x - y, a, b), limits)


def _multiply(left: _Value, right: _Value, limits: ParserLimits) -> _Value:
    if left.matrix is not None and right.matrix is not None:
        a, b = left.matrix, right.matrix
        if a.cols != b.rows:
            raise MatrixDimensionError(f"Cannot multiply a {a.rows}×{a.cols} by a {b.rows}×{b.cols} matrix.")
        _check(_mul_bound(left.bound, right.bound, a.cols), a.rows, b.cols, limits)
        return _matrix_value(_compute(lambda x, y: x * y, a, b), limits)
    bound = _mul_bound(left.bound, right.bound, 1)
    if left.matrix is None and right.matrix is None:
        _check(bound, 1, 1, limits)
        return _scalar_value(_compute(lambda x, y: x * y, left.scalar, right.scalar), limits)
    matrix, scalar = (left.matrix, right.scalar) if left.matrix is not None else (right.matrix, left.scalar)
    _check(bound, matrix.rows, matrix.cols, limits)
    return _matrix_value(_compute(lambda m, s: m * s, matrix, scalar), limits)


def _divide(left: _Value, right: _Value, limits: ParserLimits) -> _Value:
    if right.matrix is not None:
        raise MatrixDimensionError("Division by a matrix is not supported; use 'inv' for the inverse.")
    if right.scalar.is_zero:
        raise UndefinedExpressionError("Division by zero.")
    reciprocal = _scalar_value(_compute(lambda s: Integer(1) / s, right.scalar), limits)
    return _multiply(left, reciprocal, limits)


def _negate(value: _Value, limits: ParserLimits) -> _Value:
    if value.matrix is None:
        return _scalar_value(_compute(lambda s: -s, value.scalar), limits)
    return _matrix_value(_compute(lambda m: -m, value.matrix), limits)


def _power(base: _Value, exponent: int, limits: ParserLimits) -> _Value:
    matrix = base.matrix
    if matrix.rows != matrix.cols:
        raise MatrixDimensionError(f"Only a square matrix can be raised to a power (this one is {matrix.rows}×{matrix.cols}).")
    if exponent == 0:
        return _matrix_value(ImmutableMatrix.eye(matrix.rows), limits)
    bound = base.bound
    for _ in range(exponent - 1):  # bound of A^exponent, checked before anything is multiplied
        bound = _mul_bound(bound, base.bound, matrix.cols)
        _check(bound, matrix.rows, matrix.cols, limits)
    result = base
    for _ in range(exponent - 1):  # at most MAX_MATRIX_POWER - 1 checked multiplications
        result = _multiply(result, base, limits)
    return result


# ---------------------------------------------------------------------------
# Literals: [[1, 2], [3, 4]] and [1, 2; 3, 4]
# ---------------------------------------------------------------------------

def _split_top(text: str, separator: str, offset: int) -> list[tuple[str, int]]:
    """Split at separator outside parentheses into (part, absolute start)."""
    parts, depth, start = [], 0, 0
    for index, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                raise MathSyntaxError("Unmatched ')'", offset + index)
        elif char == separator and depth == 0:
            parts.append((text[start:index], offset + start))
            start = index + 1
    if depth != 0:
        raise MathSyntaxError("Unclosed '('", offset + len(text))
    parts.append((text[start:], offset + start))
    return parts


def _row_entries(text: str, offset: int) -> list[tuple[str, int]]:
    entries = _split_top(text, ",", offset)
    if len(entries) == 1 and not entries[0][0].strip(" \t"):
        raise MathSyntaxError("A matrix cannot be empty or have an empty row", offset)
    for entry, start in entries:
        if not entry.strip(" \t"):
            raise MathSyntaxError("Empty matrix entry (check for ',,' or a trailing ',')", start)
    return entries


def _rows_of(literal: str, offset: int, allow_vector: bool) -> list[list[tuple[str, int]]]:
    """Structure of one literal (outer brackets included), without parsing any entry."""
    inner, inner_offset = literal[1:-1], offset + 1
    stripped = inner.lstrip(" \t")
    if stripped.startswith("["):  # nested form [[...], [...]]
        if ";" in inner:
            raise MathSyntaxError("Do not mix '[[...], [...]]' and ';' row syntax", offset)
        rows, index = [], 0
        while True:
            while index < len(inner) and inner[index] in " \t":
                index += 1
            if index >= len(inner) or inner[index] != "[":
                raise MathSyntaxError("Expected a row in brackets, e.g. [[1, 2], [3, 4]]", inner_offset + index)
            close = inner.find("]", index)
            if close == -1 or "[" in inner[index + 1:close]:
                raise MathSyntaxError("Matrices can have only two levels of brackets", inner_offset + index)
            rows.append(_row_entries(inner[index + 1:close], inner_offset + index + 1))
            index = close + 1
            while index < len(inner) and inner[index] in " \t":
                index += 1
            if index == len(inner):
                return rows
            if inner[index] != ",":
                raise MathSyntaxError("Rows must be separated by ',', e.g. [[1, 2], [3, 4]]", inner_offset + index)
            index += 1
    if ";" not in inner:
        if not allow_vector:
            raise MathSyntaxError(
                "A single bracket list is ambiguous here; write [[1, 2]] for a row or [1; 2] for a column", offset
            )
        return [[entry] for entry in _row_entries(inner, inner_offset)]  # b vector -> column
    return [_row_entries(row, start) for row, start in _split_top(inner, ";", inner_offset)]


class _TokenBudget:
    """Tokens of one input: all matrix entries and the text around the matrices share max_tokens,
    so splitting an input into entries cannot exceed the limit of a single expression.
    One budget per call of a public function; never shared."""

    __slots__ = ("_limits", "_used")

    def __init__(self, limits: ParserLimits) -> None:
        self._limits = limits
        self._used = 0

    def spend(self, count: int) -> None:
        self._used += count
        check_token_count(self._used, self._limits)


def _parse_entry(text: str, limits: ParserLimits, budget: _TokenBudget) -> Expr:
    tokens = tokenize(text, limits)
    budget.spend(len(tokens) - 1)  # before the entry is parsed or built
    node = g.parse_expression_tokens(tokens, limits)
    check_constant_sizes(node, limits)
    return build(node, limits)


def _parse_literal(
    literal: str, offset: int, limits: ParserLimits, budget: _TokenBudget, allow_vector: bool = False
) -> ImmutableMatrix:
    rows = _rows_of(literal, offset, allow_vector)
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise MatrixDimensionError("All rows of a matrix must have the same number of entries.")
    if len(rows) > MAX_NUMERIC_SIZE or width > MAX_NUMERIC_SIZE:  # before any entry is parsed
        raise LimitExceededError(
            "max_matrix_size", f"A matrix can be at most {MAX_NUMERIC_SIZE}×{MAX_NUMERIC_SIZE} (this one is {len(rows)}×{width})."
        )
    matrix = ImmutableMatrix([[_parse_entry(entry, limits, budget) for entry, _ in row] for row in rows])
    _matrix_value(matrix, limits)  # size limit for symbolic matrices, complexity, finiteness
    return matrix


# ---------------------------------------------------------------------------
# Matrix expressions: literals -> placeholder tokens -> safe grammar -> checked evaluation
# ---------------------------------------------------------------------------

def _placeholder(index: int) -> str:
    return _PLACEHOLDER_BASE + "'" * (index + 1)


def _tokens_and_literals(
    text: str, offset: int, limits: ParserLimits, budget: _TokenBudget
) -> tuple[tuple[Token, ...], dict[str, ImmutableMatrix]]:
    tokens: list[Token] = []
    literals: dict[str, ImmutableMatrix] = {}

    def add_chunk(chunk: str, start: int) -> None:
        if chunk.strip(" \t"):
            for token in tokenize(chunk, limits)[:-1]:
                tokens.append(Token(token.kind, token.text, offset + start + token.position))

    index = start = 0
    while index < len(text):
        char = text[index]
        if char == "]":
            raise MathSyntaxError("Unmatched ']'", offset + index)
        if char != "[":
            index += 1
            continue
        depth, close = 0, index
        while close < len(text):
            depth += {"[": 1, "]": -1}.get(text[close], 0)
            if depth == 0:
                break
            close += 1
        if depth != 0:
            raise MathSyntaxError("Unclosed '['", offset + index)
        if len(literals) == MAX_MATRIX_LITERALS:
            raise LimitExceededError("max_matrix_literals", f"At most {MAX_MATRIX_LITERALS} matrices are allowed in one input.")
        add_chunk(text[start:index], start)
        name = _placeholder(len(literals))
        literals[name] = _parse_literal(text[index:close + 1], offset + index, limits, budget)
        tokens.append(Token(SYMBOL, name, offset + index))
        index = start = close + 1
    add_chunk(text[start:], start)
    budget.spend(len(tokens))
    tokens.append(Token(END, "", offset + len(text)))
    return tuple(tokens), literals


def _has_placeholder(node: g.Node) -> bool:
    if isinstance(node, g.Symbol):
        return node.name.startswith(_PLACEHOLDER_BASE + "'")
    if isinstance(node, (g.Number, g.Constant)):
        return False
    if isinstance(node, (g.Negate, g.Factorial)):
        return _has_placeholder(node.operand)
    if isinstance(node, g.Sum):
        return _has_placeholder(node.first) or any(_has_placeholder(term) for _, term in node.rest)
    if isinstance(node, g.Product):
        return _has_placeholder(node.first) or any(_has_placeholder(factor) for _, factor, _ in node.rest)
    if isinstance(node, g.Power):
        return _has_placeholder(node.base) or _has_placeholder(node.exponent)
    if isinstance(node, g.Call):
        return any(_has_placeholder(argument) for argument in node.args)
    raise TypeError(f"Unknown AST node: {type(node).__name__}")


class _Evaluator:
    """One evaluator per input: holds the literals of that input and the limits, nothing shared."""

    def __init__(self, literals: dict[str, ImmutableMatrix], limits: ParserLimits) -> None:
        self._literals = MappingProxyType(dict(literals))
        self._limits = limits

    def evaluate(self, node: g.Node) -> _Value:
        limits = self._limits
        if not _has_placeholder(node):
            check_constant_sizes(node, limits)
            return _scalar_value(build(node, limits), limits)
        if isinstance(node, g.Symbol):
            return _matrix_value(self._literals[node.name], limits)
        if isinstance(node, g.Negate):
            return _negate(self.evaluate(node.operand), limits)
        if isinstance(node, g.Sum):
            value = self.evaluate(node.first)
            for operator, term in node.rest:
                value = _add(value, self.evaluate(term), operator, limits)
            return value
        if isinstance(node, g.Product):
            value = self.evaluate(node.first)
            for operator, factor, implicit in node.rest:
                right = self.evaluate(factor)
                if implicit and (value.matrix is not None or right.matrix is not None):
                    raise AmbiguousNotationError("Write '*' between a matrix and what it multiplies, e.g. 2*[[1, 2]]")
                value = _multiply(value, right, limits) if operator == "*" else _divide(value, right, limits)
            return value
        if isinstance(node, g.Power):
            return self._power(node)
        raise MathSyntaxError("Functions and factorials of matrices are not supported")

    def _power(self, node: g.Power) -> _Value:
        if _has_placeholder(node.exponent):
            raise MathSyntaxError("A matrix cannot be used as an exponent")
        base = self.evaluate(node.base)
        if base.matrix is None:  # placeholder only in the exponent was rejected above
            raise MathSyntaxError("A matrix cannot be used as an exponent")
        if isinstance(node.exponent, g.Symbol) and node.exponent.name == _TRANSPOSE:
            return _matrix_value(base.matrix.T, self._limits)
        exponent = self.evaluate(node.exponent).scalar
        if not exponent.is_Integer:
            raise MathSyntaxError("A matrix power must be a whole number or T (transpose), e.g. A^2 or A^T")
        if exponent < 0:
            raise MathSyntaxError("Negative matrix powers are not supported; use 'inv' for the inverse")
        if exponent > MAX_MATRIX_POWER:
            raise LimitExceededError("max_matrix_power", f"A matrix power can be at most {MAX_MATRIX_POWER}.")
        return _power(base, int(exponent), self._limits)


def _expression_ast(text: str, offset: int, limits: ParserLimits, budget: _TokenBudget) -> tuple[g.Node, _Evaluator]:
    if not text.strip(" \t"):
        raise MathSyntaxError("Expected a matrix expression", offset)
    tokens, literals = _tokens_and_literals(text, offset, limits, budget)
    if not literals:
        raise MathSyntaxError("No matrix found; write matrices as [[1, 2], [3, 4]] or [1, 2; 3, 4]", offset)
    return g.parse_expression_tokens(tokens, limits), _Evaluator(literals, limits)


def _matrix_expression(text: str, offset: int, limits: ParserLimits, budget: _TokenBudget) -> ImmutableMatrix:
    node, evaluator = _expression_ast(text, offset, limits, budget)
    value = evaluator.evaluate(node)
    if value.matrix is None:
        raise MathSyntaxError("Expected a matrix, but this expression is a scalar", offset)
    return value.matrix


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def _require_square(operation: str, matrix: ImmutableMatrix) -> None:
    if operation in _SQUARE_OPERATIONS and matrix.rows != matrix.cols:
        raise MatrixDimensionError(
            f"{_SQUARE_OPERATIONS[operation]} needs a square matrix (this one is {matrix.rows}×{matrix.cols})."
        )


def _flat_vector(text: str) -> bool:
    stripped = text.strip(" \t")
    return (
        stripped.startswith("[") and stripped.endswith("]") and stripped.count("[") == 1
        and stripped.count("]") == 1 and ";" not in stripped
    )


def _linear_system(body: str, offset: int, limits: ParserLimits, budget: _TokenBudget) -> SafeMatrixCommand:
    lhs, rhs = body.split("=", 1)
    rhs_offset = offset + len(lhs) + 1
    head = lhs.rstrip(" \t")
    letter = head[-1:] if head else ""
    before = head[-2:-1]
    if not (letter.isascii() and letter.isalpha()) or (before.isascii() and (before.isalnum() or before == "_")):
        raise MathSyntaxError("A matrix equation must have the form A * x = b with a one-letter unknown x", offset)
    if letter in CONSTANT_NAMES:
        raise MathSyntaxError(f"'{letter}' is a constant; use another letter for the unknown vector", offset + len(head) - 1)
    head = head[:-1].rstrip(" \t")
    if head.endswith("*"):
        head = head[:-1]
    matrix = _matrix_expression(head, offset, limits, budget)

    if _flat_vector(rhs):
        start = rhs_offset + rhs.index("[")
        rhs_matrix = _parse_literal(rhs.strip(" \t"), start, limits, budget, allow_vector=True)
    else:
        rhs_matrix = _matrix_expression(rhs, rhs_offset, limits, budget)
    if rhs_matrix.cols != 1:
        raise MatrixDimensionError(f"b must be a column vector (got {rhs_matrix.rows}×{rhs_matrix.cols}).")
    if rhs_matrix.rows != matrix.rows:
        raise MatrixDimensionError(f"A is {matrix.rows}×{matrix.cols} but b has {rhs_matrix.rows} rows.")
    unknown = re.compile(re.escape(letter) + r"[0-9]*")
    names = {symbol.name for symbol in matrix.free_symbols | rhs_matrix.free_symbols}
    if any(unknown.fullmatch(name) for name in names):
        raise AmbiguousNotationError(
            f"The unknowns are named {letter}1, {letter}2, ...; do not use '{letter}' or those names inside A or b"
        )
    return SafeMatrixCommand("solve_linear", matrix, rhs=rhs_matrix, variable=Symbol(letter))


def parse_safe_matrix_command(text: str, limits: ParserLimits = DEFAULT_LIMITS) -> SafeMatrixCommand:
    """Safely parse a matrix command, matrix arithmetic, a bare matrix or A * x = b."""
    check_limits_object(limits)
    if not isinstance(text, str):
        raise MathSyntaxError("Input must be text.")
    text = str.__str__(text)  # plain str copy: a str subclass cannot override indexing or len
    check_input_length(text, limits)
    offset = len(text) - len(text.lstrip(" \t"))
    body = text.strip(" \t")
    if not body:
        raise MathSyntaxError("Please enter a matrix.")
    budget = _TokenBudget(limits)

    if "=" in body:
        if body.count("=") > 1:
            raise MathSyntaxError("Only one '=' is allowed in a matrix equation", offset + body.index("=", body.index("=") + 1))
        solve = _SOLVE_RE.match(body)
        start = solve.end() if solve else 0
        return _linear_system(body[start:], offset + start, limits, budget)

    command = _COMMAND_RE.match(body)
    if command:
        operation = _COMMAND_OPERATION[" ".join(command.group(1).lower().split())]
        matrix = _matrix_expression(body[command.end():], offset + command.end(), limits, budget)
        _require_square(operation, matrix)
        return SafeMatrixCommand(operation, matrix)

    node, evaluator = _expression_ast(body, offset, limits, budget)
    if (
        isinstance(node, g.Power) and isinstance(node.exponent, g.Symbol) and node.exponent.name == _TRANSPOSE
        and isinstance(node.base, g.Symbol) and _has_placeholder(node.base)
    ):
        return SafeMatrixCommand("transpose", evaluator.evaluate(node.base).matrix)
    value = evaluator.evaluate(node)
    if value.matrix is None:
        raise MathSyntaxError("Expected a matrix, but this expression is a scalar", offset)
    operation = "inspect" if isinstance(node, g.Symbol) else "arithmetic"
    return SafeMatrixCommand(operation, value.matrix)


def parse_safe_matrix(text: str, limits: ParserLimits = DEFAULT_LIMITS) -> ImmutableMatrix:
    """Safely parse one matrix expression such as '[[1, 2], [3, 4]] * [1; 1]' into a matrix."""
    check_limits_object(limits)
    if not isinstance(text, str):
        raise MathSyntaxError("Input must be text.")
    text = str.__str__(text)
    check_input_length(text, limits)
    return _matrix_expression(text, 0, limits, _TokenBudget(limits))
