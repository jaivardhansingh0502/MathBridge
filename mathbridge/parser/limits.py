"""Parser-level resource limits for untrusted maths input.

These limits protect the *parser and expression builder*: they run before any
SymPy object is created and they never compute a huge number just to find out
that it is huge. Sizes of constant sub-expressions are estimated with base-10
logarithms instead (for example 9^9^9 is rejected because 9^9 > 100 is too big
an exponent, without ever computing 9^9^9).

They do NOT limit solver work (integrate, solve, simplify, plotting). Those need
CPU-time, wall-clock and memory limits in a separate worker process, which is
planned for Task 02C and is not implemented here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class ParserLimits:
    """Configurable parser limits. Defaults come from the Task 02A proposal (provisional)."""

    max_input_length: int = 1000
    max_tokens: int = 300
    max_depth: int = 30
    max_number_digits: int = 50
    max_exponent: int = 100
    max_result_digits: int = 1000
    max_integral_order: int = 6  # integrals in one multiple integral (command layer, Task 02B-2 step 4B)

    def __post_init__(self) -> None:
        for name, value in (
            ("max_input_length", self.max_input_length),
            ("max_tokens", self.max_tokens),
            ("max_depth", self.max_depth),
            ("max_number_digits", self.max_number_digits),
            ("max_exponent", self.max_exponent),
            ("max_result_digits", self.max_result_digits),
            ("max_integral_order", self.max_integral_order),
        ):
            if type(value) is not int or value < 1:
                raise TypeError(f"ParserLimits.{name} must be a positive int, got {value!r}")


DEFAULT_LIMITS = ParserLimits()


class LimitExceededError(ValueError):
    """Raised when input is larger or deeper than the configured parser limits."""

    def __init__(self, limit_name: str, message: str) -> None:
        self.limit_name = limit_name
        super().__init__(message)


class UndefinedExpressionError(ValueError):
    """Raised when a constant part of the input is undefined (e.g. 1/0, 0^-1, (-1)!)."""


def check_input_length(text: str, limits: ParserLimits) -> None:
    if len(text) > limits.max_input_length:
        raise LimitExceededError(
            "max_input_length",
            f"Input is too long ({len(text)} characters; limit is {limits.max_input_length}).",
        )


def check_token_count(count: int, limits: ParserLimits) -> None:
    if count > limits.max_tokens:
        raise LimitExceededError(
            "max_tokens",
            f"Expression has too many parts ({count} tokens; limit is {limits.max_tokens}).",
        )


def check_limits_object(limits: object) -> None:
    if not isinstance(limits, ParserLimits):
        raise TypeError("limits must be a ParserLimits instance")


def check_number_digits(number_text: str, position: int, limits: ParserLimits) -> None:
    """Check a number literal before anything converts it (int, Fraction or Float).

    Besides the digit count, the decimal exponent of scientific notation is bounded here:
    '1e999999999' has few digits but Fraction('1e999999999') would build a billion-digit integer.
    """
    digits = sum(ch in "0123456789" for ch in number_text)
    if digits > limits.max_number_digits:
        raise LimitExceededError(
            "max_number_digits",
            f"Number at position {position + 1} has {digits} digits; limit is {limits.max_number_digits}.",
        )
    lowered = number_text.lower()
    if "e" in lowered:
        exponent = int(lowered.partition("e")[2])  # at most max_number_digits digits: cheap
        if abs(exponent) > limits.max_result_digits + limits.max_number_digits:
            raise LimitExceededError(
                "max_result_digits",
                f"Number at position {position + 1} is too large or too small "
                f"(limit is about {limits.max_result_digits} digits).",
            )


def check_depth(depth: int, limits: ParserLimits) -> None:
    if depth > limits.max_depth:
        raise LimitExceededError(
            "max_depth",
            f"Expression is nested too deeply (limit is {limits.max_depth} levels of brackets, "
            "function calls, signs and powers).",
        )


# ---------------------------------------------------------------------------
# Size estimation for constant sub-expressions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Size:
    """Estimated size of a constant value: log10(|value|) and, when cheap, the exact value."""

    log10: float  # -inf means exactly zero
    exact: Fraction | None


_UNKNOWN = None  # symbolic or not worth estimating (x, sin(2), oo, ...)

_MAX_FACTORIAL_LOG10 = 6  # 10^6! already has 5.5 million digits: never worth estimating further

# Functions whose result can be far larger (or smaller) than their argument: estimated so that
# exp(1.0e999) or exp(exp(100.0)) are rejected before SymPy evaluates them numerically.
_EXPONENTIAL_GROWTH = frozenset({"exp", "sinh", "cosh", "sech", "csch"})
# Functions whose result has about the same size as the argument: estimated so that
# 2^abs(10^50) or abs(10^50)! cannot hide a huge value from the checks.
_SIZE_PRESERVING = frozenset({"abs", "floor", "ceil", "ceiling", "sign", "min", "max", "sqrt", "cbrt"})


def _log10_of(value: Fraction) -> float:
    """log10(|value|) using bit shifts, so long integers never become huge floats."""
    if value == 0:
        return -math.inf

    def _log10_int(number: int) -> float:
        shift = max(number.bit_length() - 60, 0)
        return math.log10(number >> shift) + shift * math.log10(2)

    return _log10_int(abs(value.numerator)) - _log10_int(value.denominator)


def _exact_bits(value: Fraction) -> int:
    return max(value.numerator.bit_length(), value.denominator.bit_length())


def _max_exact_bits(limits: ParserLimits) -> int:
    return math.ceil(limits.max_result_digits * math.log2(10))


def _known(value: Fraction, limits: ParserLimits) -> _Size:
    """An exact value; its numerator and denominator are both kept below max_result_digits.

    Bounding both parts (not just the value) stops inputs such as ((1 + 1/7^100)^100)^100,
    whose value stays near 1 while the exact fraction grows to millions of digits.
    """
    if _exact_bits(value) > _max_exact_bits(limits):
        raise LimitExceededError(
            "max_result_digits",
            f"An exact fraction in this expression would need more than {limits.max_result_digits} digits.",
        )
    return _check_size(_Size(_log10_of(value), value), limits)


def _digits_from_log10(log10: float) -> int:
    return 1 if log10 == -math.inf else max(1, math.floor(log10) + 1)


def _check_size(size: _Size, limits: ParserLimits) -> _Size:
    if size.log10 != -math.inf and abs(size.log10) >= limits.max_result_digits:
        raise LimitExceededError(
            "max_result_digits",
            f"A number in this expression would have about {_digits_from_log10(abs(size.log10))} digits; "
            f"limit is {limits.max_result_digits}.",
        )
    return size


def _check_exponent(exponent: _Size, limits: ParserLimits) -> None:
    too_big = (
        abs(exponent.exact) > limits.max_exponent
        if exponent.exact is not None
        else exponent.log10 > math.log10(limits.max_exponent)
    )
    if too_big:
        raise LimitExceededError(
            "max_exponent",
            f"Exponent is too large (limit is {limits.max_exponent}).",
        )


def check_constant_sizes(node, limits: ParserLimits = DEFAULT_LIMITS) -> None:
    """Walk an AST and reject constant parts that are too big or undefined, without computing them."""
    _estimate(node, limits)


def _estimate(node, limits: ParserLimits) -> _Size | None:
    from mathbridge.parser import grammar as g  # local import: grammar imports this module

    if isinstance(node, g.Number):
        return _known(Fraction(node.text), limits)  # exponent already bounded by check_number_digits

    if isinstance(node, g.Constant):
        if node.name == "pi":
            return _Size(math.log10(math.pi), None)
        if node.name in {"e", "E"}:
            return _Size(math.log10(math.e), None)
        if node.name == "I":
            return _Size(0.0, None)
        return _UNKNOWN  # infinity: SymPy handles oo symbolically

    if isinstance(node, g.Symbol):
        return _UNKNOWN

    if isinstance(node, g.Negate):
        inner = _estimate(node.operand, limits)
        if inner is None:
            return None
        return _Size(inner.log10, -inner.exact if inner.exact is not None else None)

    if isinstance(node, g.Sum):
        parts = [_estimate(node.first, limits)] + [_estimate(term, limits) for _, term in node.rest]
        if any(part is None for part in parts):
            return None
        if all(part.exact is not None for part in parts):
            total = parts[0].exact
            for (operator, _), part in zip(node.rest, parts[1:]):
                total = total + part.exact if operator == "+" else total - part.exact
                _known(total, limits)  # bound every intermediate fraction, not only the result
            return _known(total, limits)
        biggest = max(part.log10 for part in parts)
        return _check_size(_Size(biggest + math.log10(len(parts)), None), limits)

    if isinstance(node, g.Product):
        parts = [_estimate(node.first, limits)] + [_estimate(factor, limits) for _, factor, _ in node.rest]
        for (operator, _, _), part in zip(node.rest, parts[1:]):
            if operator == "/" and part is not None and part.exact == 0:
                raise UndefinedExpressionError("Division by zero or undefined expression.")
        if any(part is None for part in parts):
            return None
        if any(part.log10 == -math.inf for part in parts):
            return _known(Fraction(0), limits)
        log10 = parts[0].log10
        for (operator, _, _), part in zip(node.rest, parts[1:]):
            log10 = log10 + part.log10 if operator == "*" else log10 - part.log10
        _check_size(_Size(log10, None), limits)
        if all(part.exact is not None for part in parts):
            value = parts[0].exact
            for (operator, _, _), part in zip(node.rest, parts[1:]):
                value = value * part.exact if operator == "*" else value / part.exact
                _known(value, limits)  # bound every intermediate fraction, not only the result
            return _known(value, limits)
        return _Size(log10, None)

    if isinstance(node, g.Power):
        base = _estimate(node.base, limits)
        exponent = _estimate(node.exponent, limits)
        if exponent is None:
            return None
        _check_exponent(exponent, limits)
        if base is None:
            return None
        exponent_value = float(exponent.exact) if exponent.exact is not None else 10 ** exponent.log10
        if base.log10 == -math.inf:
            if exponent.exact is not None and exponent.exact < 0:
                raise UndefinedExpressionError("Division by zero or undefined expression.")
            return _UNKNOWN
        size = _check_size(_Size(base.log10 * exponent_value, None), limits)
        if base.exact is not None and exponent.exact is not None and exponent.exact.denominator == 1:
            power = abs(int(exponent.exact))
            if (_exact_bits(base.exact) - 1) * power >= _max_exact_bits(limits):
                # (bits - 1) * power is a lower bound for the bits of the exact power, so this
                # rejects before computing; anything that passes is at most `power` bits over
                # the limit, cheap to compute, and then checked exactly by _known.
                raise LimitExceededError(
                    "max_result_digits",
                    f"An exact fraction in this expression would need more than "
                    f"{limits.max_result_digits} digits.",
                )
            return _known(base.exact ** int(exponent.exact), limits)
        return size

    if isinstance(node, g.Factorial):
        inner = _estimate(node.operand, limits)
        if inner is None:
            return None
        if inner.exact is not None and inner.exact.denominator == 1:
            n = int(inner.exact)
            if n < 0:
                raise UndefinedExpressionError("Factorial of a negative integer is undefined.")
            if inner.log10 > _MAX_FACTORIAL_LOG10:  # checked before any float conversion of n
                raise LimitExceededError("max_result_digits", "Factorial argument is too large.")
            log10 = math.lgamma(n + 1) / math.log(10)
            _check_size(_Size(log10, None), limits)
            return _known(Fraction(math.factorial(n)), limits)
        if inner.log10 > 4:
            raise LimitExceededError("max_result_digits", "Factorial argument is too large.")
        value = float(inner.exact) if inner.exact is not None else 10 ** inner.log10
        log10 = math.lgamma(value + 1) / math.log(10) if value > -1 else 0.0
        return _check_size(_Size(log10, None), limits)

    if isinstance(node, g.Call):
        return _estimate_call(node.name, [_estimate(argument, limits) for argument in node.args], limits)

    raise TypeError(f"Unknown AST node: {type(node).__name__}")


def _estimate_call(name: str, args: list[_Size | None], limits: ParserLimits) -> _Size | None:
    """Estimate allowlisted function results that SymPy may evaluate to a (possibly huge) number."""
    if name in _EXPONENTIAL_GROWTH:
        (argument,) = args
        if argument is None:
            return _UNKNOWN
        if argument.log10 == -math.inf:
            return _Size(0.0, None)  # exp(0) = cosh(0) = 1; sinh(0) = 0 and csch(0) is caught by the builder
        if argument.log10 > math.log10(limits.max_result_digits) + 1:
            raise LimitExceededError(
                "max_result_digits",
                f"'{name}' of such a large number would have more than {limits.max_result_digits} digits.",
            )
        magnitude = float(abs(argument.exact)) if argument.exact is not None else 10**argument.log10
        return _check_size(_Size(magnitude / math.log(10), None), limits)

    if name not in _SIZE_PRESERVING or any(argument is None for argument in args):
        return _UNKNOWN

    if name in {"sqrt", "cbrt"}:
        (argument,) = args
        if argument.log10 == -math.inf:
            return _known(Fraction(0), limits)
        return _Size(argument.log10 / (2 if name == "sqrt" else 3), None)

    if all(argument.exact is not None for argument in args):
        values = [argument.exact for argument in args]
        if name == "abs":
            exact = abs(values[0])
        elif name == "floor":
            exact = Fraction(math.floor(values[0]))
        elif name in {"ceil", "ceiling"}:
            exact = Fraction(math.ceil(values[0]))
        elif name == "sign":
            exact = Fraction((values[0] > 0) - (values[0] < 0))
        else:
            exact = min(values) if name == "min" else max(values)
        return _known(exact, limits)

    # Not exact (pi, e, I or a float-like estimate): keep a size estimate only.
    if name == "sign":
        return _Size(0.0, None)
    return _Size(max(argument.log10 for argument in args), None)
