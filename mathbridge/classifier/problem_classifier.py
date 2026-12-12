"""Classify parsed math input into problem categories."""

from dataclasses import dataclass

from sympy import Poly, degree

from mathbridge.parser.expression_parser import ParsedProblem


@dataclass(frozen=True)
class ProblemClassification:
    """Detected category and metadata for a parsed problem."""

    category: str  # "graph" | "matrix" | "multi_integral" | "double_integral" | "integral" | "partial_derivative" | "derivative" | "system" | "equation" | "equality_check" | "expression"
    label: str
    has_square: bool


def _is_linear_system(problem: ParsedProblem) -> bool:
    """Return True if every equation in the system is linear in the variables."""
    if not problem.variables:
        return False
    for lhs, rhs in problem.equations:
        try:
            poly = Poly(lhs - rhs, *problem.variables)
            if poly.total_degree() > 1:
                return False
        except Exception:
            return False
    return True


def _detect_square(problem: ParsedProblem) -> bool:
    """Return True if the problem contains a degree-2 polynomial or square power."""
    if problem.has_square:
        return True
    exprs = (
        [lhs - rhs for lhs, rhs in problem.equations]
        if problem.equations
        else [problem.lhs]
    )
    for expr in exprs:
        if problem.variables:
            try:
                poly = Poly(expr, problem.variables[0])
                if degree(poly) == 2:
                    return True
            except Exception:
                pass
    return False


def _equation_label(problem: ParsedProblem, has_square: bool) -> str:
    """Return a degree-accurate label for a single equation."""
    if len(problem.variables) == 1:
        var = problem.variables[0]
        try:
            deg = Poly(problem.lhs - problem.rhs, var).degree()
        except Exception:
            deg = -1
        if deg == 1:
            return "Linear Equation"
        if deg == 2:
            return "Quadratic Equation"
        if deg == 3:
            return "Cubic Equation"
        if deg >= 4:
            return f"Degree-{deg} Polynomial Equation"
    return "Quadratic Equation" if has_square else "Equation"


def _multi_integral_label(order: int, is_definite: bool) -> str:
    """Return human-friendly label for 2D, 3D, or N-fold integration."""
    prefix = "Definite" if is_definite else "Indefinite"
    names = {2: "Double", 3: "Triple", 4: "Quadruple"}
    kind = names.get(order, f"{order}-Fold")
    return f"{prefix} {kind} Integration"


_MATRIX_LABELS = {
    "det": "Matrix Determinant",
    "inv": "Matrix Inverse",
    "transpose": "Matrix Transpose",
    "rref": "Matrix Row Reduction (RREF)",
    "rank": "Matrix Rank",
    "trace": "Matrix Trace",
    "eigenvalues": "Matrix Eigenvalues",
    "eigenvectors": "Matrix Eigenvectors",
    "solve_linear": "Matrix Linear System (Ax = b)",
    "arithmetic": "Matrix Arithmetic",
    "inspect": "Matrix Inspection",
}


def classify_problem(problem: ParsedProblem) -> ProblemClassification:
    """Determine what kind of math problem the user entered."""
    if problem.operation == "ode":
        order = problem.ode_order
        order_name = {1: "1st-Order", 2: "2nd-Order", 3: "3rd-Order"}.get(order, f"{order}th-Order")
        ivp = " (IVP)" if problem.ode_ics else ""
        return ProblemClassification(
            category="ode",
            label=f"{order_name} Differential Equation{ivp}",
            has_square=False,
        )

    if problem.operation == "limit":
        label = "One-Sided Limit" if problem.limit_dir in {"+", "-"} else "Limit Evaluation"
        return ProblemClassification(
            category="limit",
            label=label,
            has_square=False,
        )

    if problem.operation == "taylor":
        label = (
            "Maclaurin Series Expansion"
            if problem.limit_point == 0
            else "Taylor Series Expansion"
        )
        return ProblemClassification(
            category="taylor",
            label=label,
            has_square=False,
        )

    if problem.operation == "graph3d":
        label = (
            "3D Multi-Surface Graph"
            if len(problem.graph_exprs) > 1
            else "3D Surface Graph"
        )
        return ProblemClassification(
            category="graph3d",
            label=label,
            has_square=False,
        )

    if problem.operation == "graph":
        label = (
            "2D Multi-Curve Graph"
            if len(problem.graph_exprs) > 1
            else "2D Function Graph"
        )
        return ProblemClassification(
            category="graph",
            label=label,
            has_square=False,
        )

    if problem.operation == "matrix":
        label = _MATRIX_LABELS.get(problem.matrix_op or "inspect", "Matrix Operation")
        return ProblemClassification(
            category="matrix",
            label=label,
            has_square=False,
        )

    has_square = _detect_square(problem)

    if problem.operation in {"double_integrate", "multi_integrate"}:
        order = max(2, problem.integral_order)
        is_definite = problem.multi_limits is not None or problem.double_limits is not None
        category = "double_integral" if order == 2 else "multi_integral"
        return ProblemClassification(
            category=category,
            label=_multi_integral_label(order, is_definite),
            has_square=has_square,
        )

    if problem.operation == "integrate":
        label = (
            "Definite Integration"
            if problem.limits is not None
            else "Indefinite Integration"
        )
        return ProblemClassification(
            category="integral",
            label=label,
            has_square=has_square,
        )

    if problem.operation == "partial" or (
        problem.operation == "diff"
        and (len(problem.variables) > 1 or len(set(problem.wrt_vars)) > 1)
    ):
        return ProblemClassification(
            category="partial_derivative",
            label="Partial Differentiation",
            has_square=has_square,
        )

    if problem.operation == "diff":
        order = len(problem.wrt_vars) if len(problem.wrt_vars) > 1 else 1
        label = (
            "Differentiation"
            if order == 1
            else {2: "2nd-Order Differentiation", 3: "3rd-Order Differentiation"}.get(
                order, f"{order}th-Order Differentiation"
            )
        )
        return ProblemClassification(
            category="derivative",
            label=label,
            has_square=has_square,
        )

    if len(problem.equations) > 1:
        label = (
            "Linear System of Equations"
            if _is_linear_system(problem)
            else "Nonlinear System of Equations"
        )
        return ProblemClassification(
            category="system",
            label=label,
            has_square=has_square,
        )

    if problem.has_equals:
        if problem.variables:
            return ProblemClassification(
                category="equation",
                label=_equation_label(problem, has_square),
                has_square=has_square,
            )
        return ProblemClassification(
            category="equality_check",
            label="Equality Check",
            has_square=has_square,
        )

    label = "Square / Power Expression" if has_square else "Expression"
    return ProblemClassification(
        category="expression",
        label=label,
        has_square=has_square,
    )
