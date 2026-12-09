"""Format SymPy expressions into clean, readable terminal math with Unicode symbols."""

import re

from sympy import Expr, N, Pow, Rational
from sympy.printing.str import StrPrinter


class MathUnicodePrinter(StrPrinter):
    """Print SymPy expressions using √, ∛, superscripts, and clean spacing."""

    def _print_ImaginaryUnit(self, expr) -> str:
        return "i"

    def _print_Pi(self, expr) -> str:
        return "π"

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


def format_math(expr: Expr) -> str:
    """Format a SymPy expression with √ symbols, superscripts, and clean spacing."""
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
