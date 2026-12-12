"""Parse matrix expressions, commands (det, inv, rref, eigen, ...), and Ax = b systems."""

import re
from typing import Any

from sympy import E, Matrix, MatrixBase, Symbol, acos, asin, atan, csc, oo, pi
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    split_symbols_custom,
    standard_transformations,
)

_MATRIX_TRANSFORMATIONS = standard_transformations + (
    split_symbols_custom(lambda sym: sym != "Matrix"),
    implicit_multiplication_application,
    convert_xor,
)

_MATRIX_LOCAL_DICT = {
    "Matrix": Matrix,
    "e": E,
    "pi": pi,
    "oo": oo,
    "inf": oo,
    "cosec": csc,
    "arcsin": asin,
    "arccos": acos,
    "arctan": atan,
}

_MATRIX_COMMAND_RE = re.compile(
    r"^(det|determinant\s+of|determinant|inv|inverse\s+of|inverse|transpose\s+of|transpose|"
    r"rref\s+of|rref|rank\s+of|rank|trace\s+of|trace|"
    r"eigenvalues\s+of|eigenvalues|eigen\s+of|eigen|eigenvectors\s+of|eigenvectors)\s+(.+)$",
    flags=re.IGNORECASE,
)

_COMMAND_ALIASES = {
    "det": "det",
    "determinant": "det",
    "determinant of": "det",
    "inv": "inv",
    "inverse": "inv",
    "inverse of": "inv",
    "transpose": "transpose",
    "transpose of": "transpose",
    "rref": "rref",
    "rref of": "rref",
    "rank": "rank",
    "rank of": "rank",
    "trace": "trace",
    "trace of": "trace",
    "eigenvalues": "eigenvalues",
    "eigenvalues of": "eigenvalues",
    "eigen": "eigenvalues",
    "eigen of": "eigenvalues",
    "eigenvectors": "eigenvectors",
    "eigenvectors of": "eigenvectors",
}


def looks_like_matrix_input(text: str) -> bool:
    """Return True if the raw user input targets matrix operations or bracketed matrices."""
    stripped = text.strip()
    if _MATRIX_COMMAND_RE.match(stripped):
        return True
    if "[[" in stripped:
        return True
    if re.search(r"\[[^\[\]]*;[^\[\]]*\]", stripped):
        return True
    return False


def _convert_semicolon_matrices(text: str) -> str:
    """Convert MATLAB-style '[1, 2; 3, 4]' into '[[1, 2], [3, 4]]'."""
    def _replace(match: re.Match) -> str:
        inner = match.group(1).strip()
        rows = [row.strip() for row in inner.split(";") if row.strip()]
        if not rows:
            raise ValueError("Matrix cannot be empty.")
        return "[" + ", ".join(f"[{row}]" for row in rows) + "]"

    return re.sub(r"\[([^\[\]]*;[^\[\]]*)\]", _replace, text)


def _rewrite_matrix_literals(text: str) -> str:
    """Wrap '[[...]]' matrix literals with 'Matrix([[...]])' and rewrite '^T' transpose."""
    normalized = _convert_semicolon_matrices(text)
    normalized = re.sub(r"\^T\b", ".T", normalized)

    out: list[str] = []
    idx = 0
    length = len(normalized)
    while idx < length:
        if normalized[idx] == "[" and idx + 1 < length and normalized[idx + 1] == "[":
            depth = 0
            end = idx
            while end < length:
                if normalized[end] == "[":
                    depth += 1
                elif normalized[end] == "]":
                    depth -= 1
                    if depth == 0:
                        break
                end += 1
            if depth != 0:
                raise ValueError("Unclosed matrix bracket '['.")
            literal = normalized[idx : end + 1]
            out.append(f"Matrix({literal})")
            idx = end + 1
        else:
            out.append(normalized[idx])
            idx += 1
    return "".join(out)


def parse_matrix_expr(text: str) -> Matrix:
    """Evaluate a matrix expression (e.g. '[[1, 2], [3, 4]] * [[2, 0], [1, 2]]') into a SymPy Matrix."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Matrix expression cannot be empty.")
    if cleaned.startswith("(") and cleaned.endswith(")") and _has_matching_outer_parens(cleaned):
        cleaned = cleaned[1:-1].strip()
    rewritten = _rewrite_matrix_literals(cleaned)
    try:
        value: Any = parse_expr(
            rewritten,
            local_dict=_MATRIX_LOCAL_DICT,
            transformations=_MATRIX_TRANSFORMATIONS,
        )
    except TypeError as exc:
        raise ValueError(
            "Invalid matrix operation (check dimensions — scalars can multiply a matrix, not be added or subtracted)."
        ) from exc
    except Exception as exc:
        raise ValueError(f"Could not parse matrix expression: '{text.strip()}' ({exc})") from exc

    if not isinstance(value, MatrixBase):
        raise ValueError(f"Expected a matrix expression, got: '{text.strip()}'")
    if value.rows == 0 or value.cols == 0:
        raise ValueError("Matrix cannot be empty.")
    return Matrix(value)


def _has_matching_outer_parens(text: str) -> bool:
    """Return True if the opening '(' at index 0 closes only at the last character."""
    depth = 0
    for idx, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and idx < len(text) - 1:
                return False
    return depth == 0


def parse_matrix_command(text: str) -> tuple[str, Matrix, Any]:
    """Parse a matrix command, matrix arithmetic expression, or Ax = b linear system."""
    stripped = text.strip()

    # Handle Ax = b linear matrix equations (with optional 'solve ' prefix).
    eq_candidate = re.sub(r"^solve\s+", "", stripped, flags=re.IGNORECASE).strip()
    if "=" in eq_candidate:
        parts = eq_candidate.split("=")
        if len(parts) != 2:
            raise ValueError("Only one '=' sign is allowed in a matrix equation.")
        lhs_text, rhs_text = parts[0].strip(), parts[1].strip()
        ax_match = re.match(r"^(.+?)\s*\*?\s*([a-zA-Z])$", lhs_text)
        if not ax_match:
            raise ValueError("Matrix equation must have the form 'A * x = b'.")
        matrix_a = parse_matrix_expr(ax_match.group(1))
        if re.fullmatch(r"\[[^\[\];]+\]", rhs_text):
            flat_items = [item.strip() for item in rhs_text[1:-1].split(",") if item.strip()]
            rhs_text = "[" + ", ".join(f"[{item}]" for item in flat_items) + "]"
        rhs_vec = parse_matrix_expr(rhs_text)
        var_name = Symbol(ax_match.group(2))
        return "solve_linear", matrix_a, (var_name, rhs_vec)

    cmd_match = _MATRIX_COMMAND_RE.match(stripped)
    if cmd_match:
        raw_cmd = re.sub(r"\s+", " ", cmd_match.group(1).strip().lower())
        op = _COMMAND_ALIASES[raw_cmd]
        mat = parse_matrix_expr(cmd_match.group(2))
        return op, mat, None

    # Bare matrix arithmetic or bare matrix inspection.
    has_binary_ops = bool(
        re.search(r"\]\s*(?:\+|\-|\*|\^|\*\*|\.T)|\)\s*(?:\+|\-|\*|\^)|(?:\+|\-|\*)\s*\[", stripped)
    )
    if re.search(r"\]\s*\^T$", stripped) and not re.search(r"\]\s*(?:\+|\-|\*|\^|\*\*)\s", stripped):
        base_mat = parse_matrix_expr(re.sub(r"\^T$", "", stripped).strip())
        return "transpose", base_mat, None

    mat = parse_matrix_expr(stripped)
    op = "arithmetic" if has_binary_ops else "inspect"
    return op, mat, None
