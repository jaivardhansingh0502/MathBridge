"""Solve matrix and linear-algebra operations using SymPy."""

from typing import Any

from sympy import Matrix, Symbol, linsolve, simplify

from mathbridge.classifier.problem_classifier import ProblemClassification
from mathbridge.parser.expression_parser import ParsedProblem


def _require_square(mat: Matrix, op_label: str) -> None:
    """Ensure a matrix is square before running square-only operations."""
    if mat.rows != mat.cols:
        raise ValueError(f"{op_label} requires a square matrix, got {mat.rows}×{mat.cols}.")


def solve_matrix_problem(
    problem: ParsedProblem,
    classification: ProblemClassification,
) -> dict[str, Any]:
    """Execute a parsed matrix operation and return structured result data."""
    mat: Matrix = problem.lhs  # type: ignore[assignment]
    op = problem.matrix_op or "inspect"

    if op == "det":
        _require_square(mat, "Determinant")
        return {"op": op, "matrix": mat, "answer": simplify(mat.det())}

    if op == "inv":
        _require_square(mat, "Matrix inverse")
        det_val = simplify(mat.det())
        if det_val == 0:
            raise ValueError("Matrix is singular (determinant = 0), so its inverse does not exist.")
        return {"op": op, "matrix": mat, "answer": mat.inv(), "det": det_val}

    if op == "transpose":
        return {"op": op, "matrix": mat, "answer": mat.T}

    if op == "rref":
        reduced, pivots = mat.rref()
        return {"op": op, "matrix": mat, "answer": reduced, "pivots": pivots}

    if op == "rank":
        reduced, pivots = mat.rref()
        return {"op": op, "matrix": mat, "answer": len(pivots), "rref": reduced, "pivots": pivots}

    if op == "trace":
        _require_square(mat, "Matrix trace")
        return {"op": op, "matrix": mat, "answer": simplify(mat.trace())}

    if op == "eigenvalues":
        _require_square(mat, "Eigenvalues")
        lam = Symbol("λ")
        charpoly = mat.charpoly(lam).as_expr()
        return {
            "op": op,
            "matrix": mat,
            "answer": mat.eigenvals(),
            "charpoly": charpoly,
        }

    if op == "eigenvectors":
        _require_square(mat, "Eigenvectors")
        return {"op": op, "matrix": mat, "answer": mat.eigenvects()}

    if op == "solve_linear":
        var_name, rhs_vec = problem.matrix_rhs
        if rhs_vec.cols != 1:
            raise ValueError(f"Right-hand side vector must be a column vector, got {rhs_vec.rows}×{rhs_vec.cols}.")
        if mat.rows != rhs_vec.rows:
            raise ValueError(
                f"Dimension mismatch: {mat.rows}×{mat.cols} matrix cannot match {rhs_vec.rows}×1 vector."
            )
        unknowns = [Symbol(f"{var_name}{i + 1}") for i in range(mat.cols)]
        sol_set = linsolve((mat, rhs_vec), unknowns)
        if not sol_set:
            return {"op": op, "matrix": mat, "rhs": rhs_vec, "unknowns": unknowns, "answer": None}
        sol_tuple = next(iter(sol_set))
        sol_vec = Matrix(list(sol_tuple))
        return {
            "op": op,
            "matrix": mat,
            "rhs": rhs_vec,
            "unknowns": unknowns,
            "answer": sol_vec,
        }

    if op == "arithmetic":
        return {"op": op, "matrix": mat, "answer": mat}

    # "inspect": summary of matrix properties.
    summary: dict[str, Any] = {
        "shape": (mat.rows, mat.cols),
        "rank": mat.rank(),
    }
    if mat.rows == mat.cols:
        det_val = simplify(mat.det())
        summary["det"] = det_val
        summary["trace"] = simplify(mat.trace())
        if det_val != 0:
            summary["inverse"] = mat.inv()
    return {"op": "inspect", "matrix": mat, "answer": mat, "summary": summary}
