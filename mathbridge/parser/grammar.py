"""Pratt parser that turns allowed tokens into a small mathematical AST.

The AST only contains maths: numbers, symbols, constants, + - * / ^, unary minus,
factorial and calls to allowlisted functions. Building SymPy objects from it is
a separate step (builder.py), so nothing in this file can run user text.

Binding powers (higher binds tighter):

    + -            10   left-associative
    * / implicit   20   left-associative (so 1/2x means (1/2)*x, as before)
    unary - +      25   (-x^2 means -(x^2))
    ^ (and **)     40   right-associative (2^3^2 = 2^9)
    !              50   postfix (2^3! = 2^(3!))

Function application:

    sin(x), log(x, 2), max(a, b)      explicit arguments
    sin x, sin 2x, sin x^2            implicit argument: one term, no * or /
    sin^2(x), sin^2 x                 means (sin(x))^2
    sin^-1(x)                         rejected as ambiguous (arcsin or 1/sin?)
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from mathbridge.parser.limits import DEFAULT_LIMITS, ParserLimits, check_depth
from mathbridge.parser.tokenizer import (
    CONSTANT,
    END,
    FUNCTION,
    FUNCTION_ARITY,
    FUNCTION_LIKE_GREEK,
    LPAREN,
    NUMBER,
    OPERATOR,
    ROOT,
    RPAREN,
    SYMBOL,
    AmbiguousNotationError,
    MathSyntaxError,
    Token,
    tokenize,
)

# ---------------------------------------------------------------------------
# AST nodes (immutable)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Number:
    text: str  # exactly as typed, e.g. "2", "0.5", "2.5e-3"


@dataclass(frozen=True, slots=True)
class Symbol:
    name: str


@dataclass(frozen=True, slots=True)
class Constant:
    name: str  # one of tokenizer.CONSTANT_NAMES


@dataclass(frozen=True, slots=True)
class Negate:
    operand: "Node"


@dataclass(frozen=True, slots=True)
class Sum:
    first: "Node"
    rest: tuple[tuple[str, "Node"], ...]  # ("+" | "-", term)


@dataclass(frozen=True, slots=True)
class Product:
    first: "Node"
    rest: tuple[tuple[str, "Node", bool], ...]  # ("*" | "/", factor, written_implicitly)


@dataclass(frozen=True, slots=True)
class Power:
    base: "Node"
    exponent: "Node"


@dataclass(frozen=True, slots=True)
class Factorial:
    operand: "Node"


@dataclass(frozen=True, slots=True)
class Call:
    name: str  # one of tokenizer.FUNCTION_ARITY
    args: tuple["Node", ...]


Node = Number | Symbol | Constant | Negate | Sum | Product | Power | Factorial | Call

# Binding powers
_SUM_BP = 10
_PRODUCT_BP = 20
_UNARY_BP = 25
_POWER_BP = 40
_FACTORIAL_BP = 50

_STARTS_IMPLICIT_FACTOR = frozenset({SYMBOL, CONSTANT, FUNCTION, LPAREN, ROOT})

_INVERSE_NAMES = MappingProxyType({
    "sin": "asin", "cos": "acos", "tan": "atan", "sec": "asec", "csc": "acsc", "cosec": "acsc",
    "cot": "acot", "sinh": "asinh", "cosh": "acosh", "tanh": "atanh", "coth": "acoth",
})


def _describe(token: Token) -> str:
    if token.kind == END:
        return "the end of the input"
    return f"'{token.text}'"


class _Parser:
    """One parser per input: all state is local, nothing is shared between requests."""

    def __init__(self, tokens: tuple[Token, ...], limits: ParserLimits) -> None:
        self._tokens = tokens
        self._index = 0
        self._depth = 0
        self._limits = limits

    # -- token helpers -----------------------------------------------------

    def _peek(self) -> Token:
        return self._tokens[self._index]

    def _advance(self) -> Token:
        token = self._tokens[self._index]
        if token.kind != END:
            self._index += 1
        return token

    def _is_operator(self, token: Token, *symbols: str) -> bool:
        return token.kind == OPERATOR and token.text in symbols

    def _enter(self) -> None:
        self._depth += 1
        check_depth(self._depth, self._limits)

    def _leave(self) -> None:
        self._depth -= 1

    def _expect_closing(self, opening: Token) -> None:
        token = self._peek()
        if token.kind != RPAREN:
            raise MathSyntaxError(
                f"Missing ')' to close the '(' at position {opening.position + 1}; found {_describe(token)}",
                token.position,
            )
        self._advance()

    # -- Pratt core ----------------------------------------------------------

    def expression(self, min_bp: int) -> Node:
        left = self._nud(self._advance())
        while True:
            token = self._peek()
            if self._is_operator(token, "+", "-"):
                bp = _SUM_BP
            elif self._is_operator(token, "*", "/"):
                bp = _PRODUCT_BP
            elif self._is_operator(token, "^"):
                bp = _POWER_BP
            elif self._is_operator(token, "!"):
                bp = _FACTORIAL_BP
            elif token.kind in _STARTS_IMPLICIT_FACTOR:
                bp = _PRODUCT_BP
            elif token.kind == NUMBER:
                raise MathSyntaxError(
                    f"Missing operator before the number '{token.text}'; write '*' or '^' explicitly",
                    token.position,
                )
            else:
                break
            if bp <= min_bp:
                break
            left = self._led(token, left)
        return left

    def _led(self, token: Token, left: Node) -> Node:
        if self._is_operator(token, "+", "-"):
            self._advance()
            right = self.expression(_SUM_BP)
            rest = left.rest if isinstance(left, Sum) else ()
            first = left.first if isinstance(left, Sum) else left
            return Sum(first, rest + ((token.text, right),))

        if self._is_operator(token, "*", "/") or token.kind in _STARTS_IMPLICIT_FACTOR:
            implicit = token.kind != OPERATOR
            if not implicit:
                self._advance()
            right = self.expression(_PRODUCT_BP)
            if token.text == "/" and not implicit and self._bare_atom_before_implicit(right, allow_bracket=False):
                raise AmbiguousNotationError(
                    "Division followed by an implied product is ambiguous (e.g. 1/2x): "
                    "write (1/2)x or 1/(2x)",
                    self._peek().position,
                )
            operator = "*" if implicit else token.text
            rest = left.rest if isinstance(left, Product) else ()
            first = left.first if isinstance(left, Product) else left
            return Product(first, rest + ((operator, right, implicit),))

        if self._is_operator(token, "^"):
            self._advance()
            self._enter()
            exponent = self.expression(_POWER_BP - 1)  # right-associative
            self._leave()
            if self._bare_atom_before_implicit(exponent, allow_bracket=True):
                raise AmbiguousNotationError(
                    "A power followed directly by a letter is ambiguous (e.g. e^2x or x^2y): "
                    "write e^(2x) or (e^2)x",
                    self._peek().position,
                )
            return Power(left, exponent)

        # "!" postfix
        self._advance()
        if self._is_operator(self._peek(), "!"):
            raise MathSyntaxError("Double factorial '!!' is not supported", self._peek().position)
        return Factorial(left)

    def _bare_atom_before_implicit(self, operand: Node, allow_bracket: bool) -> bool:
        """True for '2' in '1/2x' or 'e^2x': an unbracketed single item followed by an implied product.

        allow_bracket=True keeps 'x^2(x + 1)' valid (it is used by existing tests and only has one
        reading); for division '1/2(x+1)' is rejected because it has two common readings.
        """
        core = operand.operand if isinstance(operand, Negate) else operand
        if not isinstance(core, (Number, Symbol, Constant)):
            return False
        if self._tokens[self._index - 1].kind == RPAREN:
            return False  # the operand itself was bracketed, e.g. 1/(2)x
        following = self._peek()
        if following.kind == LPAREN:
            return not allow_bracket
        return following.kind in {SYMBOL, CONSTANT, FUNCTION, ROOT}

    def _nud(self, token: Token) -> Node:
        if token.kind == NUMBER:
            return Number(token.text)

        if token.kind == SYMBOL:
            if token.text in FUNCTION_LIKE_GREEK and self._peek().kind == LPAREN:
                raise AmbiguousNotationError(
                    f"'{token.text}(...)' is ambiguous: write {token.text}*(...) for multiplication; "
                    f"the {token.text} special function is not supported",
                    token.position,
                )
            return Symbol(token.text)

        if token.kind == CONSTANT:
            return Constant(token.text)

        if token.kind == LPAREN:
            if self._peek().kind == RPAREN:
                raise MathSyntaxError("Empty brackets '()'", token.position)
            self._enter()
            inner = self.expression(0)
            self._expect_closing(token)
            self._leave()
            return inner

        if self._is_operator(token, "-", "+"):
            self._enter()
            operand = self.expression(_UNARY_BP)
            self._leave()
            return Negate(operand) if token.text == "-" else operand

        if token.kind == FUNCTION:
            return self._function(token)

        if token.kind == ROOT:
            return self._root(token)

        if token.kind == END:
            raise MathSyntaxError("The expression ended unexpectedly", token.position)
        if token.kind == RPAREN:
            raise MathSyntaxError("Unexpected ')'", token.position)
        raise MathSyntaxError(f"Unexpected {_describe(token)}", token.position)

    # -- functions and roots -------------------------------------------------

    def _function(self, token: Token) -> Node:
        name = token.text
        power: int | None = None
        if self._is_operator(self._peek(), "^"):
            self._advance()
            power = self._function_power(name)

        if self._peek().kind == LPAREN:
            opening = self._advance()
            if self._peek().kind == RPAREN:
                raise MathSyntaxError(f"'{name}()' needs an argument, e.g. {name}(x)", opening.position)
            self._enter()
            args = [self.expression(0)]
            while self._is_operator(self._peek(), ","):
                self._advance()
                args.append(self.expression(0))
            self._expect_closing(opening)
            self._leave()
        else:
            args = [self._implicit_argument(name, token)]

        low, high = FUNCTION_ARITY[name]
        if not low <= len(args) <= high:
            expected = str(low) if low == high else f"{low} to {high}"
            raise MathSyntaxError(f"'{name}' takes {expected} argument(s), got {len(args)}", token.position)

        node: Node = Call(name, tuple(args))
        if power is not None:
            exponent: Node = Number(str(abs(power)))
            node = Power(node, Negate(exponent) if power < 0 else exponent)
        return node

    def _function_power(self, name: str) -> int:
        """Read the n in sin^n(x): a whole number, optionally signed and bracketed."""
        start = self._peek()
        opening = self._advance() if start.kind == LPAREN else None
        sign = 1
        if self._is_operator(self._peek(), "-", "+"):
            sign = -1 if self._advance().text == "-" else 1
        number = self._peek()
        if number.kind != NUMBER or not number.text.isdigit():
            raise MathSyntaxError(
                f"In function powers like {name}^2(x) the power must be a whole number; "
                f"write ({name}(x))^(...) for other powers",
                number.position,
            )
        self._advance()
        if opening is not None:
            self._expect_closing(opening)
        value = sign * int(number.text)
        if value == -1:
            inverse = _INVERSE_NAMES.get(name)
            if inverse:
                hint = f"write {inverse}(x) for the inverse function or 1/{name}(x) for the reciprocal"
            else:
                hint = f"write 1/{name}(x) for the reciprocal"
            raise AmbiguousNotationError(f"'{name}^-1' is ambiguous: {hint}", start.position)
        return value

    def _implicit_argument(self, name: str, function_token: Token) -> Node:
        """Parse the argument of 'sin x', 'sin 2x', 'sin x^2': one term without * or /."""
        token = self._peek()
        if token.kind in {END, RPAREN} or self._is_operator(token, "*", "/", "^", "!", "=", ","):
            raise MathSyntaxError(f"'{name}' needs an argument, e.g. {name}(x)", function_token.position)

        self._enter()
        negative = False
        if self._is_operator(token, "-", "+"):
            negative = self._advance().text == "-"

        factors = [self.expression(_PRODUCT_BP)]
        while self._peek().kind in {SYMBOL, CONSTANT}:
            factors.append(self.expression(_PRODUCT_BP))

        follower = self._peek()
        if not (
            follower.kind in {END, RPAREN, FUNCTION}
            or self._is_operator(follower, "+", "-", "=", ",")
        ):
            raise AmbiguousNotationError(
                f"'{name}' without brackets is ambiguous here; write {name}(...) with brackets, "
                f"e.g. {name}(x)*y or {name}(x*y)",
                follower.position,
            )
        self._leave()

        argument: Node = factors[0]
        if len(factors) > 1:
            argument = Product(factors[0], tuple(("*", factor, True) for factor in factors[1:]))
        return Negate(argument) if negative else argument

    def _root(self, token: Token) -> Node:
        """√x, √(x+1), 2√3: the root applies to the next single item only."""
        following = self._peek()
        if following.kind == OPERATOR:
            raise MathSyntaxError("Use brackets after a root sign here, e.g. √(-4)", following.position)
        self._enter()
        operand = self._nud(self._advance())
        self._leave()
        if self._tokens[self._index - 1].kind != RPAREN and self._peek().kind in _STARTS_IMPLICIT_FACTOR:
            raise AmbiguousNotationError(
                "A root followed directly by another item is ambiguous (e.g. √2x): write √(2x) or (√2)x",
                self._peek().position,
            )
        if self._is_operator(self._peek(), "^", "!"):
            raise AmbiguousNotationError(
                "A power or factorial right after a root is ambiguous; write (√x)^2 or √(x^2)",
                self._peek().position,
            )
        return Call(token.text, (operand,))

    # -- top level -------------------------------------------------------------

    def expect_end(self) -> None:
        token = self._peek()
        if token.kind == END:
            return
        if self._is_operator(token, "="):
            raise MathSyntaxError("'=' is not allowed here (this looks like an equation)", token.position)
        if self._is_operator(token, ","):
            raise MathSyntaxError("Commas are only allowed between function arguments", token.position)
        if token.kind == RPAREN:
            raise MathSyntaxError("Unmatched ')'", token.position)
        raise MathSyntaxError(f"Unexpected {_describe(token)}", token.position)


def parse_expression_ast(text: str, limits: ParserLimits = DEFAULT_LIMITS) -> Node:
    """Parse one expression (no '=') into an AST."""
    parser = _Parser(tokenize(text, limits), limits)
    node = parser.expression(0)
    parser.expect_end()
    return node


def parse_equation_ast(text: str, limits: ParserLimits = DEFAULT_LIMITS) -> tuple[Node, Node]:
    """Parse 'lhs = rhs' (exactly one '=') into two ASTs."""
    parser = _Parser(tokenize(text, limits), limits)
    first = parser._peek()
    if parser._is_operator(first, "="):
        raise MathSyntaxError("The left side of the equation is empty", first.position)
    lhs = parser.expression(0)
    equals = parser._peek()
    if not parser._is_operator(equals, "="):
        if equals.kind == END:
            raise MathSyntaxError("An equation needs '='", equals.position)
        parser.expect_end()
    parser._advance()
    if parser._peek().kind == END:
        raise MathSyntaxError("The right side of the equation is empty", parser._peek().position)
    rhs = parser.expression(0)
    if parser._is_operator(parser._peek(), "="):
        raise MathSyntaxError("Only one '=' is allowed in an equation", parser._peek().position)
    parser.expect_end()
    return lhs, rhs
