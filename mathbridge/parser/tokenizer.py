"""Turn untrusted maths text into a short list of explicitly allowed tokens.

This is the first stage of the safe parser (tokenizer -> grammar -> limits ->
builder). Nothing here evaluates the input: every character is either matched
against a fixed table of allowed mathematical symbols or rejected with a
MathSyntaxError that says where the problem is.

Identifier rules (decided here, before any parsing):

* Exact names win: functions (sin, ln, ...), constants (pi, e, oo, ...) and
  Greek letters (alpha, beta, theta, ...).
* Indexed variables stay one symbol: x1, x12, x_1, x_max, theta2.
* Short letter runs (2-3 letters) are implicit products: xy -> x*y.
* Anything else (velocity, sinx, log10, xy2, ...) is rejected with a hint,
  so unknown words are never silently turned into products.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from types import MappingProxyType

from mathbridge.parser.limits import (
    DEFAULT_LIMITS,
    ParserLimits,
    check_input_length,
    check_limits_object,
    check_number_digits,
    check_token_count,
)


class MathSyntaxError(ValueError):
    """Raised when the input is not valid, supported mathematical notation."""

    def __init__(self, message: str, position: int | None = None) -> None:
        self.position = position
        if position is not None:
            message = f"{message} (at position {position + 1})"
        super().__init__(message)


class AmbiguousNotationError(MathSyntaxError):
    """Raised when notation has more than one common meaning and must be clarified."""


# ---------------------------------------------------------------------------
# Allowed vocabulary (immutable, shared safely between requests)
# ---------------------------------------------------------------------------

# name -> (minimum argument count, maximum argument count)
FUNCTION_ARITY = MappingProxyType(
    {
        **{name: (1, 1) for name in (
            "sin", "cos", "tan", "sec", "csc", "cosec", "cot",
            "asin", "acos", "atan", "asec", "acsc", "acot",
            "arcsin", "arccos", "arctan", "arcsec", "arccsc", "arccot",
            "sinh", "cosh", "tanh", "sech", "csch", "coth",
            "asinh", "acosh", "atanh", "acoth", "arcsinh", "arccosh", "arctanh",
            "exp", "ln", "sqrt", "cbrt", "abs", "floor", "ceil", "ceiling", "sign",
        )},
        "log": (1, 2),
        "min": (1, 10),
        "max": (1, 10),
    }
)

CONSTANT_NAMES = frozenset({"pi", "e", "E", "I", "oo", "inf", "infinity"})

GREEK_NAMES = frozenset(
    {
        "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta",
        "iota", "kappa", "lambda", "lamda", "mu", "nu", "xi", "omicron", "rho",
        "sigma", "tau", "upsilon", "phi", "chi", "psi", "omega",
        "Gamma", "Delta", "Theta", "Lambda", "Xi", "Sigma", "Phi", "Psi", "Omega",
    }
)

# Greek names that the old parser treated as SymPy special functions.
# "gamma(x)" is ambiguous (gamma times x, or the Gamma function), so it is rejected.
FUNCTION_LIKE_GREEK = frozenset({"beta", "gamma", "zeta"})

# Words that are commands, English or undefined values. Inside an expression they
# are almost always a mistake, so they get a clear message instead of being split
# into single-letter products.
RESERVED_WORDS = MappingProxyType(
    {
        **{word: "is a command word, not part of an expression" for word in (
            "det", "inv", "lim", "int", "sum", "del", "mod", "deg", "rad", "wrt",
        )},
        **{word: "is an English word, not maths" for word in (
            "to", "as", "at", "of", "is", "by", "if", "in", "on", "or",
            "and", "not", "for", "the", "from",
        )},
        **{word: "is not a number" for word in ("nan", "zoo", "none", "null", "undefined", "error")},
        **{f"d{letter}": "looks like a differential; put it at the end of an integral command" for letter in "xyztuvw"},
    }
)

UNICODE_OPERATORS = MappingProxyType(
    {"−": "-", "·": "*", "⋅": "*", "∙": "*", "×": "*", "÷": "/"}
)
UNICODE_CONSTANTS = MappingProxyType({"π": "pi", "∞": "oo"})
UNICODE_GREEK = MappingProxyType(
    {
        "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "ϵ": "epsilon",
        "ζ": "zeta", "η": "eta", "θ": "theta", "ϑ": "theta", "ι": "iota", "κ": "kappa",
        "λ": "lambda", "μ": "mu", "ν": "nu", "ξ": "xi", "ο": "omicron", "ρ": "rho",
        "σ": "sigma", "τ": "tau", "υ": "upsilon", "φ": "phi", "ϕ": "phi", "χ": "chi",
        "ψ": "psi", "ω": "omega", "Γ": "Gamma", "Δ": "Delta", "Θ": "Theta", "Λ": "Lambda",
        "Ξ": "Xi", "Σ": "Sigma", "Φ": "Phi", "Ψ": "Psi", "Ω": "Omega",
    }
)
SUPERSCRIPT_DIGITS = MappingProxyType(
    {"⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9"}
)
ROOT_SIGNS = MappingProxyType({"√": "sqrt", "∛": "cbrt"})

ASCII_OPERATORS = frozenset("+-*/^!=,")
_ASCII_DIGITS = frozenset("0123456789")
MAX_SPLIT_WORD_LENGTH = 3

# Multi-letter names that must never be hidden inside a split word (e.g. "xpi", "lnx").
_PROTECTED_SUBWORDS = tuple(
    sorted(
        {name for name in (*FUNCTION_ARITY, *CONSTANT_NAMES, *GREEK_NAMES) if len(name) >= 2},
        key=len,
        reverse=True,
    )
)

_NUMBER_RE = re.compile(r"([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_INDEXED_SUFFIX_RE = re.compile(r"([0-9]+|_[A-Za-z0-9]+)")


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------

NUMBER = "NUMBER"
SYMBOL = "SYMBOL"
CONSTANT = "CONSTANT"
FUNCTION = "FUNCTION"
ROOT = "ROOT"
OPERATOR = "OPERATOR"
LPAREN = "LPAREN"
RPAREN = "RPAREN"
END = "END"


@dataclass(frozen=True, slots=True)
class Token:
    """One allowed piece of the input, with its 0-based position for error messages."""

    kind: str
    text: str
    position: int


def _resolve_word(word: str, position: int) -> list[Token]:
    """Classify one identifier, or split a short letter run, or reject it."""
    if word in FUNCTION_ARITY:
        return [Token(FUNCTION, word, position)]
    if word in CONSTANT_NAMES:
        return [Token(CONSTANT, word, position)]
    if word in GREEK_NAMES:
        return [Token(SYMBOL, word, position)]
    if word in RESERVED_WORDS:
        raise MathSyntaxError(f"'{word}' {RESERVED_WORDS[word]}", position)
    if word in {"Pi", "PI"}:
        raise MathSyntaxError(f"'{word}' is not supported; write 'pi' for π", position)

    for base_length in (1, *sorted({len(g) for g in GREEK_NAMES})):
        base, suffix = word[:base_length], word[base_length:]
        is_base = base_length == 1 or (base in GREEK_NAMES)
        if is_base and suffix and _INDEXED_SUFFIX_RE.fullmatch(suffix):
            return [Token(SYMBOL, word, position)]

    for name in _PROTECTED_SUBWORDS:
        index = word.find(name)
        if index == -1:
            continue
        if name in FUNCTION_ARITY and index == 0:
            rest = word[len(name):]
            hint = f"write {name}({rest})" if rest else f"write {name}(...)"
            if name == "log" and rest.isdigit():
                hint = f"write log(x, {rest}) for a base-{rest} logarithm"
            raise MathSyntaxError(f"'{word}' is ambiguous; {hint}", position)
        if name in FUNCTION_ARITY:
            raise MathSyntaxError(
                f"'{word}' is ambiguous; write {word[:index]}*{name}(...) with explicit '*'", position
            )
        raise MathSyntaxError(f"'{word}' is ambiguous; use '*' between names (e.g. x*{name})", position)

    if word.isalpha() and len(word) <= MAX_SPLIT_WORD_LENGTH:
        tokens = []
        for offset, letter in enumerate(word):
            kind = CONSTANT if letter in CONSTANT_NAMES else SYMBOL
            tokens.append(Token(kind, letter, position + offset))
        return tokens

    if word.isalpha():
        raise MathSyntaxError(
            f"Unknown word '{word}'. Use single-letter variables and write products with '*' (e.g. x*y*z*w)",
            position,
        )
    raise MathSyntaxError(
        f"'{word}' is ambiguous; write products with '*' (e.g. x*y2 or x*y*2)", position
    )


def tokenize(text: str, limits: ParserLimits = DEFAULT_LIMITS) -> tuple[Token, ...]:
    """Convert text into allowed tokens. Raises MathSyntaxError or LimitExceededError."""
    check_limits_object(limits)
    if not isinstance(text, str):
        raise MathSyntaxError("Input must be text.")
    text = str.__str__(text)  # plain str copy: a str subclass cannot override indexing or len
    check_input_length(text, limits)
    if not text.strip():
        raise MathSyntaxError("Please enter a mathematical expression.")

    tokens: list[Token] = []
    index = 0
    length = len(text)
    while index < length:
        char = text[index]

        if char in " \t":
            index += 1
            continue

        if char in _ASCII_DIGITS or (char == "." and index + 1 < length and text[index + 1] in _ASCII_DIGITS):
            match = _NUMBER_RE.match(text, index)
            if match is None:  # defensive: the condition above guarantees a match
                raise MathSyntaxError("Invalid number", index)
            check_number_digits(match.group(0), index, limits)
            tokens.append(Token(NUMBER, match.group(0), index))
            index = match.end()
            continue

        if char.isascii() and char.isalpha():
            match = _WORD_RE.match(text, index)
            if match is None:  # defensive: an ASCII letter always starts a word
                raise MathSyntaxError("Invalid name", index)
            word = match.group(0)
            if "__" in word or word.endswith("_"):
                raise MathSyntaxError(f"'{word}' is not a valid variable name", index)
            tokens.extend(_resolve_word(word, index))
            index = match.end()
            continue

        if char in UNICODE_GREEK:
            name = UNICODE_GREEK[char]
            suffix_match = _INDEXED_SUFFIX_RE.match(text, index + 1)
            if suffix_match:
                tokens.append(Token(SYMBOL, name + suffix_match.group(0), index))
                index = suffix_match.end()
            else:
                tokens.append(Token(SYMBOL, name, index))
                index += 1
            continue

        if char in SUPERSCRIPT_DIGITS or char == "⁻":
            start = index
            tokens.append(Token(OPERATOR, "^", index))
            if char == "⁻":
                tokens.append(Token(OPERATOR, "-", index))
                index += 1
            digits = ""
            while index < length and text[index] in SUPERSCRIPT_DIGITS:
                digits += SUPERSCRIPT_DIGITS[text[index]]
                index += 1
            if not digits:
                raise MathSyntaxError("Superscript minus must be followed by superscript digits", start)
            check_number_digits(digits, start, limits)
            tokens.append(Token(NUMBER, digits, start))
            continue

        if char == "*" and index + 1 < length and text[index + 1] == "*":
            tokens.append(Token(OPERATOR, "^", index))
            index += 2
            continue

        if char in ASCII_OPERATORS:
            tokens.append(Token(OPERATOR, char, index))
            index += 1
            continue

        if char in UNICODE_OPERATORS:
            tokens.append(Token(OPERATOR, UNICODE_OPERATORS[char], index))
            index += 1
            continue

        if char in UNICODE_CONSTANTS:
            tokens.append(Token(CONSTANT, UNICODE_CONSTANTS[char], index))
            index += 1
            continue

        if char in ROOT_SIGNS:
            tokens.append(Token(ROOT, ROOT_SIGNS[char], index))
            index += 1
            continue

        if char == "(":
            tokens.append(Token(LPAREN, char, index))
            index += 1
            continue

        if char == ")":
            tokens.append(Token(RPAREN, char, index))
            index += 1
            continue

        shown = char if char.isprintable() and not char.isspace() else f"U+{ord(char):04X}"
        raise MathSyntaxError(f"Unsupported character '{shown}'", index)

    check_token_count(len(tokens), limits)
    tokens.append(Token(END, "", length))
    return tuple(tokens)
