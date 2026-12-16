"""Safe LaTeX wrapper: validate raw LaTeX, translate it, then parse with the safe parsers.

Pipeline (one call, no shared state):

    raw LaTeX --check & normalize--> LaTeX --latex_to_mathbridge--> text --route--> safe parser

The translator (mathbridge/recognition/latex_translator.py) is reused unchanged. It is a pure
string translator (only ``re``; no eval, exec, SymPy or parse_expr), but it was not written for
hostile input: its recursion depth follows brace nesting, some of its loops are quadratic, and in a
few cases it silently drops or changes meaning (a lone integral bound, a superscript on \\lim,
``\\text{...}`` becoming words, ``x^10`` meaning x^1·0 in LaTeX). So before it runs, this module:

* bounds the raw length, characters, bracket nesting and number of commands;
* allows only the LaTeX commands and environments the translator handles correctly;
* rejects ambiguous or meaning-changing forms (``x^10``, ``\\int_0 f``, ``\\lim_{x\\to0}^{2}``,
  ``\\frac{d^2}{dx}``, ``\\partial``/``d/dx`` operators that are not at the start);
* braces single-token superscripts (``x^2`` -> ``x^{2}``), which is exactly LaTeX's meaning.

After translation the output size is checked and the text goes to exactly one safe parser
(matrix, command, ODE, equation or expression), chosen from the LaTeX structure. There is no
fallback to the old parsers.

Standalone: the application does not use this module yet (Task 02B-2, step 4).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from sympy import Symbol

from mathbridge.parser.builder import parse_safe_equation, parse_safe_expression
from mathbridge.parser.commands import SafeCommand, parse_safe_command
from mathbridge.parser.limits import DEFAULT_LIMITS, LimitExceededError, ParserLimits, check_limits_object
from mathbridge.parser.matrices import parse_safe_matrix_command
from mathbridge.parser.ode import looks_like_ode, parse_safe_ode
from mathbridge.parser.tokenizer import AmbiguousNotationError, MathSyntaxError
from mathbridge.recognition.latex_translator import latex_to_mathbridge

# Provisional limits (need team approval). The translated text must also fit ParserLimits.
MAX_LATEX_LENGTH = 2000  # raw LaTeX characters (LaTeX is more verbose than the translated text)
MAX_LATEX_DEPTH = 20  # nesting of { ( [ combined
MAX_LATEX_COMMANDS = 100  # backslash commands such as \frac or \sin
MAX_DERIVATIVE_ORDER = 10

LATEX_KINDS = frozenset({"expression", "equation", "command", "ode", "matrix"})

_SYMBOL_COMMANDS = frozenset({
    "alpha", "beta", "gamma", "delta", "epsilon", "theta", "phi", "omega", "mu", "sigma", "pi", "lambda", "infty",
})
_ALLOWED_COMMANDS = _SYMBOL_COMMANDS | frozenset({
    "sin", "cos", "tan", "sec", "csc", "cot", "sinh", "cosh", "tanh", "ln", "log", "exp", "det",
    "arcsin", "arccos", "arctan", "cdot", "times", "div",
    "frac", "dfrac", "tfrac", "sqrt", "int", "lim", "to", "rightarrow", "partial",
    "begin", "end", "left", "right", "lvert", "rvert", "mathrm",
    "displaystyle", "textstyle", "scriptstyle", "quad", "qquad",
})
_ENVIRONMENTS = frozenset({"matrix", "pmatrix", "bmatrix", "Bmatrix", "vmatrix", "smallmatrix"})
_SPACING_ESCAPES = frozenset(",;:!")
# Plain characters allowed outside commands ('&' only inside a matrix environment).
_PLAIN = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 \t\n\r+-*/=()[]{}^_,.|'!&")
_DELIMITERS = (("$$", "$$"), ("$", "$"), ("\\[", "\\]"), ("\\(", "\\)"))  # same order as the translator

_ORDER = r"(?:\^\s*\{\s*([0-9]+)\s*\})?"  # superscripts are braced by the time this is used
_D_OPERATOR_RE = re.compile(r"d" + _ORDER + r"\s*([A-Za-z])?")
_D_DENOMINATOR_RE = re.compile(r"d\s*([A-Za-z])" + _ORDER)
_PARTIAL_OPERATOR_RE = re.compile(r"\\partial(?![A-Za-z])" + _ORDER)
_PARTIAL_DENOMINATOR_RE = re.compile(r"(?:\s*\\partial\s*[A-Za-z]" + _ORDER + r")+\s*")
_PARTIAL_PART_RE = re.compile(r"\\partial\s*([A-Za-z])" + _ORDER)
_DIFFERENTIAL_RE = re.compile(r"(?:\\mathrm\{\s*d\s*\}|(?<![A-Za-z\\])d)\s*([A-Za-z])\s*$")
_LIMIT_TARGET_RE = re.compile(r"\s*([A-Za-z])\s*(?:\\to|\\rightarrow)(?![A-Za-z])\s*(.+?)\s*", re.DOTALL)
_FRAC_RE = re.compile(r"\\[dt]?frac(?![A-Za-z])")
# Translator output that starts a command, and Leibniz notation that only the command/ODE layers read.
_COMMAND_OUTPUT_RE = re.compile(r"(?:limit|integrate|diff|partial|d\^[0-9]+/d[A-Za-z]\^[0-9]+)(?= )")
_LEIBNIZ_RE = re.compile(r"d\s*(?:\^\s*\(?\s*[0-9]+\s*\)?)?\s*[A-Za-z]?\s*/\s*d\s*[A-Za-z]")


@dataclass(frozen=True, slots=True)
class SafeLatexResult:
    """kind: "expression" -> value is an Expr; "equation" -> (lhs, rhs); "command" -> SafeCommand;
    "ode" -> SafeODE; "matrix" -> SafeMatrixCommand. translated: the text that was parsed."""

    kind: str
    translated: str
    value: object


# ---------------------------------------------------------------------------
# Raw LaTeX checks and normalization (before the translator runs)
# ---------------------------------------------------------------------------

def _strip_delimiters(text: str) -> str:
    text = text.strip()
    for left, right in _DELIMITERS:
        if text.startswith(left) and text.endswith(right) and len(text) >= len(left) + len(right):
            text = text[len(left):len(text) - len(right)].strip()
    return text


def _command_at(text: str, index: int) -> str:
    """Name of the backslash command at text[index] == '\\' ('' if a non-letter follows)."""
    end = index + 1
    while end < len(text) and text[end].isascii() and text[end].isalpha():
        end += 1
    return text[index + 1:end]


def _braced(text: str, index: int) -> tuple[str, int] | None:
    """Read '{...}' at text[index] (spaces skipped); braces are known to be balanced."""
    while index < len(text) and text[index] in " \t\n\r":
        index += 1
    if index >= len(text) or text[index] != "{":
        return None
    depth = 0
    for end in range(index, len(text)):
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        if depth == 0:
            return text[index + 1:end], end + 1
    raise MathSyntaxError("Unbalanced '{' in LaTeX", index)


def _superscript(text: str, index: int, out: list[str]) -> int:
    """Normalize the superscript or subscript that starts at text[index] ('^' or '_')."""
    marker = text[index]
    position = index + 1
    while position < len(text) and text[position] in " \t":
        position += 1
    if position >= len(text):
        raise MathSyntaxError(f"'{marker}' needs something after it", index)
    char = text[position]
    if char == "{":
        out.append(marker)
        return position
    if char == "\\":
        name = _command_at(text, position)
        if name not in _SYMBOL_COMMANDS:
            raise AmbiguousNotationError(f"Write {marker}{{...}} with braces after '{marker}'", index)
        out.append(f"{marker}{{\\{name}}}" if marker == "^" else f"{marker}\\{name}")
        return position + 1 + len(name)
    following = text[position + 1] if position + 1 < len(text) else ""
    if char.isascii() and char.isalnum():
        digit_then_letter = marker == "^" and char.isdigit() and following.isascii() and following.isalpha()
        if following.isascii() and (following.isalnum() or following == ".") and not digit_then_letter:
            # LaTeX reads x^10 as x^1 followed by 0 and e^xy as e^x·y: rarely what was meant.
            # x^2y (x²·y, as in d^2y/dx^2) is standard LaTeX and is kept; x_1y is rejected
            # because the safe parser would read x_1y as one name.
            raise AmbiguousNotationError(
                f"'{marker}{char}{following}...' is ambiguous in LaTeX; write {marker}{{...}} with braces", index
            )
        out.append(f"^{{{char}}}" if marker == "^" else f"_{char}")
        return position + 1
    if marker == "^" and char in "+-":  # one-sided limit point, e.g. \lim_{x \to 0^+}
        rest = text[position + 1:].lstrip(" \t")
        if rest.startswith("}"):
            out.append(f"^{{{char}}}")
            return position + 1
    raise AmbiguousNotationError(f"Write {marker}{{...}} with braces after '{marker}'", index)


def _normalize(text: str) -> str:
    """Check characters, commands, environments and nesting; brace single-token superscripts."""
    out: list[str] = []
    depth = braces = commands = 0
    environment: str | None = None
    environment_depth = 0  # '&' and '\\\\' only at the matrix's own level, never inside braces
    row_has_content = False  # the translator silently drops empty rows: reject them
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\":
            name = _command_at(text, index)
            if not name:
                escape = text[index + 1:index + 2]
                if escape == "\\" and environment is not None and depth == environment_depth:
                    if not row_has_content:
                        raise MathSyntaxError("Empty matrix row", index)
                    following = text[index + 2:index + 3]
                    if following.isalpha() or following in ("\\", ",", ";", ":", "!"):
                        # the translator's clean-up could read '\\quad' as '\\' + '\quad' or the reverse
                        raise AmbiguousNotationError("Put a space after '\\\\' in a matrix", index)
                    out.append(text[index:index + 2])
                    index += 2
                    row_has_content = False
                    continue
                if escape in _SPACING_ESCAPES:
                    out.append(text[index:index + 2])
                    index += 2
                    continue
                if escape == "\\":
                    raise MathSyntaxError("'\\\\' (new row) is only allowed inside a matrix, outside braces", index)
                raise MathSyntaxError(f"Unsupported LaTeX '\\{escape}'", index)
            commands += 1
            if commands > MAX_LATEX_COMMANDS:
                raise LimitExceededError("max_latex_commands", f"At most {MAX_LATEX_COMMANDS} LaTeX commands are allowed.")
            if name not in _ALLOWED_COMMANDS:
                raise MathSyntaxError(f"Unsupported LaTeX command '\\{name}'", index)
            end = index + 1 + len(name)
            if name in ("begin", "end", "mathrm"):
                group = _braced(text, end)
                if group is None:
                    raise MathSyntaxError(f"'\\{name}' needs {{...}}", index)
                argument, end = group
                if name == "mathrm" and not (len(argument.strip()) == 1 and argument.strip().isalpha()):
                    raise MathSyntaxError("\\mathrm{...} may only contain one letter, e.g. \\mathrm{d}", index)
                if name == "begin":
                    if argument not in _ENVIRONMENTS:
                        raise MathSyntaxError(f"Unsupported LaTeX environment '{argument}'", index)
                    if environment is not None:
                        raise MathSyntaxError("Nested matrices are not supported", index)
                    environment, environment_depth, row_has_content = argument, depth, False
                elif name == "end":
                    if argument != environment:
                        raise MathSyntaxError(f"'\\end{{{argument}}}' does not match '\\begin{{{environment}}}'", index)
                    environment = None
            if name not in ("begin", "end"):
                row_has_content = True
            out.append(text[index:end])
            index = end
            continue
        row_has_content = row_has_content or char not in " \t\n\r"
        if char in "^_":
            index = _superscript(text, index, out)
            continue
        if char not in _PLAIN:
            shown = char if char.isprintable() and not char.isspace() else f"U+{ord(char):04X}"
            raise MathSyntaxError(f"Unsupported character '{shown}' in LaTeX", index)
        if char == "&" and (environment is None or depth != environment_depth):
            raise MathSyntaxError("'&' is only allowed inside a matrix, outside braces", index)
        if char in "{([":
            depth += 1
            braces += char == "{"
            if depth > MAX_LATEX_DEPTH:
                raise LimitExceededError("max_latex_depth", f"LaTeX is nested too deeply (limit is {MAX_LATEX_DEPTH}).")
        elif char in "})]":
            depth -= 1
            braces -= char == "}"
            if depth < 0 or braces < 0:
                raise MathSyntaxError(f"Unmatched '{char}'", index)
        out.append(char)
        index += 1
    if braces != 0 or depth != 0:
        raise MathSyntaxError("Unbalanced brackets or braces in LaTeX")
    if environment is not None:
        raise MathSyntaxError(f"Missing '\\end{{{environment}}}'")
    return "".join(out)


def _order(text: str | None) -> int:
    order = int(text) if text else 1
    if not 1 <= order <= MAX_DERIVATIVE_ORDER:
        raise LimitExceededError("max_derivative_order", f"Derivative order must be 1 to {MAX_DERIVATIVE_ORDER}.")
    return order


@dataclass(frozen=True, slots=True)
class _Expected:
    """What the LaTeX itself says a command must contain, read without the translator."""

    integral: bool = False
    bounds: tuple[str, str] | None = None  # LaTeX of (lower, upper)
    differential: str | None = None  # dx -> "x"
    limit: tuple[str, str, str] | None = None  # (variable, LaTeX of the point, direction)
    derivative: tuple[tuple[str, ...], int] | None = None  # (variables in the order applied, order)


def _check_structure(text: str) -> _Expected:
    """Reject forms that the translator would silently drop or change; return what must survive."""
    expected: dict = {}
    integrals = [m.end() for m in re.finditer(r"\\int(?![A-Za-z])", text)]
    if len(integrals) > 1:
        raise MathSyntaxError("Multiple integrals are not supported yet")
    for position in integrals:
        markers: dict[str, str] = {}
        count = 0
        index = position
        while True:
            while index < len(text) and text[index] in " \t":
                index += 1
            if index >= len(text) or text[index] not in "_^":
                break
            marker, count = text[index], count + 1
            group = _braced(text, index + 1)
            if group:  # unbraced: exactly one character (checked in _normalize)
                markers[marker], index = group
            else:
                markers[marker], index = text[index + 1], index + 2
        if count != len(markers) or len(markers) == 1:
            raise MathSyntaxError("A definite integral needs both bounds, e.g. \\int_{0}^{1}; an indefinite one none")
        tail = re.sub(r"\\[,;:!]", " ", text[index:])
        differential = _DIFFERENTIAL_RE.search(tail)
        expected.update(
            integral=True,
            bounds=(markers["_"], markers["^"]) if markers else None,
            differential=differential.group(1) if differential else None,
        )

    limits = [m.end() for m in re.finditer(r"\\lim(?![A-Za-z])", text)]
    if len(limits) > 1:
        raise MathSyntaxError("Only one \\lim is supported")
    for position in limits:
        rest = text[position:].lstrip(" \t")
        if not rest.startswith("_"):
            raise MathSyntaxError("\\lim needs a target, e.g. \\lim_{x \\to 0}")
        group = _braced(rest, 1)
        after = rest[group[1]:] if group else rest[2:]
        if after.lstrip(" \t").startswith("^"):
            raise MathSyntaxError("\\lim cannot have a superscript")
        target = _LIMIT_TARGET_RE.fullmatch(group[0]) if group else None
        if target:  # otherwise the translator rejects it
            point, direction = target.group(2), "+-"
            for suffix, side in (("^{+}", "+"), ("^{-}", "-"), ("+", "+"), ("-", "-")):
                if point.endswith(suffix) and len(point) > len(suffix):
                    point, direction = point[: -len(suffix)].strip(), side
                    break
            expected["limit"] = (target.group(1), point, direction)

    for match in _FRAC_RE.finditer(text):
        numerator = _braced(text, match.end())
        denominator = _braced(text, numerator[1]) if numerator else None
        if denominator is None:
            continue  # unbraced \frac12: left for the translator, which rejects it
        top, bottom = numerator[0].strip(), denominator[0].strip()
        leading = text[:match.start()].strip() == ""
        operator = _D_OPERATOR_RE.fullmatch(top)
        partial = _PARTIAL_OPERATOR_RE.fullmatch(top)
        if operator:
            variable = _D_DENOMINATOR_RE.fullmatch(bottom)
            if variable is None or _order(operator.group(1)) != _order(variable.group(2)):
                raise MathSyntaxError(f"Malformed derivative \\frac{{{top}}}{{{bottom}}}; e.g. \\frac{{d^{{2}}}}{{dx^{{2}}}}")
            if operator.group(2) is None and not leading:
                raise MathSyntaxError("A derivative operator \\frac{d}{dx} must come first; write it at the start")
            if operator.group(2) is None:
                expected["derivative"] = ((variable.group(1),), _order(operator.group(1)))
        elif partial or "\\partial" in top or "\\partial" in bottom:
            if not partial or not leading or _PARTIAL_DENOMINATOR_RE.fullmatch(bottom) is None:
                raise MathSyntaxError("Write partial derivatives as \\frac{\\partial^{2}}{\\partial x \\partial y} f at the start")
            parts = _PARTIAL_PART_RE.findall(bottom)
            if _order(partial.group(1)) != sum(_order(order) for _, order in parts):
                raise MathSyntaxError("The order of a partial derivative must match its denominator")
            # d^2/(dx dy) f = d/dx (d/dy f): the rightmost variable is applied first
            applied = tuple(name for name, order in reversed(parts) for _ in range(_order(order)))
            expected["derivative"] = (applied, 1)
    if "\\partial" in text and not any(True for _ in _FRAC_RE.finditer(text)):
        raise MathSyntaxError("\\partial is only supported in \\frac{\\partial}{\\partial x} at the start")
    return _Expected(**expected)


def _mismatch(what: str) -> MathSyntaxError:
    return MathSyntaxError(f"The {what} could not be translated exactly; please write it more simply")


def _latex_value(text: str, limits: ParserLimits):
    result = parse_safe_latex(text, limits)
    if result.kind != "expression":
        raise MathSyntaxError(f"Expected a number or expression, got '{text}'")
    return result.value


def _verify_command(command: SafeCommand, expected: _Expected, limits: ParserLimits) -> SafeCommand:
    """Cross-check the command against the LaTeX: the translator must not change meaning."""
    if expected.integral:
        if command.operation != "integrate":
            raise _mismatch("integral")
        bounds = None
        if expected.bounds is not None:
            bounds = (_latex_value(expected.bounds[0], limits), _latex_value(expected.bounds[1], limits))
        if command.bounds != bounds:
            raise _mismatch("integral bounds")
        if expected.differential is not None and command.variables != (Symbol(expected.differential),):
            raise _mismatch("integration variable")
    if expected.limit is not None:
        variable, point, direction = expected.limit
        if (command.operation, command.variables, command.direction) != ("limit", (Symbol(variable),), direction):
            raise _mismatch("limit")
        if command.point != _latex_value(point, limits):
            raise _mismatch("limit point")
    if expected.derivative is not None:
        variables, order = expected.derivative
        if command.operation not in ("diff", "partial") or (command.variables, command.order) != (
            tuple(Symbol(name) for name in variables), order
        ):
            raise _mismatch("derivative")
    return command


def _translate(text: str) -> str:
    try:
        return latex_to_mathbridge(text)
    except (ValueError, IndexError, KeyError, TypeError, RecursionError) as exc:
        raise MathSyntaxError(f"Could not translate the LaTeX input: {exc}") from exc


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def parse_safe_latex(latex: str, limits: ParserLimits = DEFAULT_LIMITS) -> SafeLatexResult:
    """Safely parse untrusted LaTeX such as '\\int_{0}^{1} x^{2} \\, dx' with the safe parsers."""
    check_limits_object(limits)
    if not isinstance(latex, str):
        raise MathSyntaxError("Input must be text.")
    latex = str.__str__(latex)  # plain str copy: a str subclass cannot override indexing or len
    if len(latex) > MAX_LATEX_LENGTH:
        raise LimitExceededError(
            "max_latex_length", f"LaTeX input is too long ({len(latex)} characters; limit is {MAX_LATEX_LENGTH})."
        )
    body = _strip_delimiters(latex)
    if not body:
        raise MathSyntaxError("Please enter a mathematical expression.")
    normalized = _normalize(body)
    expected = _check_structure(normalized)

    translated = _translate(normalized)
    if len(translated) > limits.max_input_length:
        raise LimitExceededError(
            "max_input_length",
            f"Translated input is too long ({len(translated)} characters; limit is {limits.max_input_length}).",
        )
    if "del/del" in translated:  # defensive: inline \partial operators are rejected above
        raise MathSyntaxError("\\partial is only supported in \\frac{\\partial}{\\partial x} at the start")

    if "\\begin" in normalized:
        return SafeLatexResult("matrix", translated, parse_safe_matrix_command(translated, limits))
    if normalized.startswith(("\\int", "\\lim", "\\frac")) and _COMMAND_OUTPUT_RE.match(translated):
        command = _verify_command(parse_safe_command(translated, limits), expected, limits)
        return SafeLatexResult("command", translated, command)
    if expected.integral or expected.limit or expected.derivative:  # defensive: never routed elsewhere
        raise MathSyntaxError("Integrals, limits and derivative operators must come first")
    if looks_like_ode(translated):
        return SafeLatexResult("ode", translated, parse_safe_ode(translated, limits))
    if _LEIBNIZ_RE.search(translated):
        raise MathSyntaxError("Derivative notation here is not supported; put \\frac{d}{dx} at the start")
    if "=" in translated:
        return SafeLatexResult("equation", translated, parse_safe_equation(translated, limits))
    return SafeLatexResult("expression", translated, parse_safe_expression(translated, limits))
