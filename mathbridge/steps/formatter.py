"""Format SymPy expressions into clean, readable terminal math with Unicode symbols."""

import re
from typing import Any

from sympy import Expr, MatrixBase, N, Pow, Rational
from sympy.printing.str import StrPrinter


class MathUnicodePrinter(StrPrinter):
    """Print SymPy expressions using √, ∛, superscripts, and clean spacing."""

    def _print_ImaginaryUnit(self, expr) -> str:
        return "i"

    def _print_Pi(self, expr) -> str:
        return "π"

    def _print_Float(self, expr) -> str:
        text = super()._print_Float(expr)
        if "." in text and "e" not in text.lower():
            trimmed = text.rstrip("0").rstrip(".")
            return trimmed if trimmed else "0"
        return text

    def _print_Pow(self, expr: Pow, rational: bool = False) -> str:
        if expr.exp == Rational(1, 2):
            inner = self._print(expr.base)
            return f"√{inner}" if expr.base.is_Atom else f"√({inner})"
        if expr.exp == Rational(-1, 2):
            inner = self._print(expr.base)
            root = f"√{inner}" if expr.base.is_Atom else f"√({inner})"
            return f"1 / {root}"
        if expr.exp == Rational(1, 3):
            return f"∛({self._print(expr.base)})"
        if expr.exp == Rational(-1, 3):
            return f"1 / ∛({self._print(expr.base)})"

        base_str = self.parenthesize(expr.base, 50)
        if expr.exp == 2:
            return f"{base_str}²"
        if expr.exp == 3:
            return f"{base_str}³"
        return f"{base_str}^{self.parenthesize(expr.exp, 50)}"


_PRINTER = MathUnicodePrinter()


def format_math(expr: Any) -> str:
    """Format a SymPy expression or Matrix with √ symbols, superscripts, and clean spacing."""
    if isinstance(expr, MatrixBase):
        rows = [
            ", ".join(format_math(expr[r, c]) for c in range(expr.cols))
            for r in range(expr.rows)
        ]
        return "[" + "; ".join(rows) + "]"
    text = _PRINTER.doprint(expr)
    # Remove noisy multiplication signs like 4*x -> 4x, 3*(...) -> 3(...), √3*i -> √3·i
    text = re.sub(r"(\d)\*([a-zA-Z(√∛])", r"\1\2", text)
    text = re.sub(r"\)\*\(", ")(", text)
    text = re.sub(r"\)\*([a-zA-Z√∛])", r")·\1", text)
    text = text.replace("*i", "i")
    text = text.replace("*", " · ")
    # Clean spacing around slashes without breaking compact fractions like 1/2
    text = re.sub(r"\s*/\s*", " / ", text)
    return text


def format_matrix_block(mat: MatrixBase, indent: str = "           ") -> list[str]:
    """Render a SymPy Matrix as cleanly aligned Unicode box rows."""
    cells = [
        [format_math(mat[r, c]) for c in range(mat.cols)]
        for r in range(mat.rows)
    ]
    col_widths = [
        max(len(cells[r][c]) for r in range(mat.rows))
        for c in range(mat.cols)
    ]
    inner_width = sum(col_widths) + 3 * max(0, mat.cols - 1) + 2
    lines = [f"{indent}┌{' ' * inner_width}┐"]
    for r in range(mat.rows):
        padded = "   ".join(cells[r][c].rjust(col_widths[c]) for c in range(mat.cols))
        lines.append(f"{indent}│ {padded} │")
    lines.append(f"{indent}└{' ' * inner_width}┘")
    return lines


def format_approx(expr: Expr) -> str | None:
    """Return a clean decimal approximation if the expression has radicals/irrationals."""
    if getattr(expr, "free_symbols", None):
        return None
    if getattr(expr, "is_Integer", False):
        return None
    if not expr.has(Pow):
        return None
    try:
        numeric = N(expr, 5)
    except Exception:
        return None
    text = str(numeric).replace("*I", "i").replace("I", "i")
    text = re.sub(r"\s*([+-])\s*", r" \1 ", text).strip()
    if text.startswith("- "):
        text = "-" + text[2:]
    return f"≈ {text}"
