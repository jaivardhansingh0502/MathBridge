"""Tests for matrix operations, symbolic matrices, eigenvalues, RREF, Ax = b, and 200 random float cases."""

import random

import pytest
from sympy import Matrix, Symbol, simplify

from mathbridge.classifier.problem_classifier import classify_problem
from mathbridge.main import solve_text
from mathbridge.parser.expression_parser import parse_math_input
from mathbridge.solver.basic_solver import solve_basic_problem
from mathbridge.steps.step_generator import generate_steps
from mathbridge.verification.verifier import verify_solution


def _solve_matrix(raw: str):
    problem = parse_math_input(raw)
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)
    explanation = generate_steps(problem, classification, result)
    verified = verify_solution(problem, result)
    return problem, classification, result, explanation, verified


def test_determinant_2x2_3x3_and_symbolic() -> None:
    _, cls1, res1, exp1, ok1 = _solve_matrix("det [[1, 2], [3, 4]]")
    assert cls1.label == "Matrix Determinant"
    assert res1.answer == -2
    assert "a·d - b·c" in " ".join(exp1.steps)
    assert ok1 is True

    _, _, res2, _, ok2 = _solve_matrix("det [2, 1, 0; 1, 3, 1; 0, 1, 2]")
    assert res2.answer == 8
    assert ok2 is True

    a, b, c, d = Symbol("a"), Symbol("b"), Symbol("c"), Symbol("d")
    _, _, res3, _, ok3 = _solve_matrix("det [[a, b], [c, d]]")
    assert simplify(res3.answer - (a * d - b * c)) == 0
    assert ok3 is True


def test_matrix_inverse_and_singular_error() -> None:
    _, cls, res, _, ok = _solve_matrix("inv [[4, 7], [2, 6]]")
    assert cls.label == "Matrix Inverse"
    assert res.answer == Matrix([[4, 7], [2, 6]]).inv()
    assert ok is True

    with pytest.raises(ValueError, match="singular"):
        _solve_matrix("inv [[1, 2], [2, 4]]")


def test_transpose_both_syntaxes() -> None:
    _, cls1, res1, _, ok1 = _solve_matrix("transpose [[1, 2, 3], [4, 5, 6]]")
    _, cls2, res2, _, ok2 = _solve_matrix("[[1, 2, 3], [4, 5, 6]]^T")
    assert cls1.label == cls2.label == "Matrix Transpose"
    assert res1.answer == res2.answer == Matrix([[1, 4], [2, 5], [3, 6]])
    assert ok1 is True and ok2 is True


def test_rref_rank_and_trace() -> None:
    _, cls_rref, res_rref, _, ok_rref = _solve_matrix("rref [[1, 2, 3], [2, 4, 6]]")
    assert cls_rref.label == "Matrix Row Reduction (RREF)"
    assert res_rref.answer == Matrix([[1, 2, 3], [0, 0, 0]])
    assert ok_rref is True

    _, cls_rank, res_rank, _, ok_rank = _solve_matrix("rank [1, 2; 2, 4]")
    assert cls_rank.label == "Matrix Rank"
    assert res_rank.answer == 1
    assert ok_rank is True

    _, cls_trace, res_trace, _, ok_trace = _solve_matrix("trace [[5, 1], [2, 9]]")
    assert cls_trace.label == "Matrix Trace"
    assert res_trace.answer == 14
    assert ok_trace is True


def test_eigenvalues_and_eigenvectors() -> None:
    _, cls_eig, res_eig, _, ok_eig = _solve_matrix("eigenvalues [[2, 1], [1, 2]]")
    assert cls_eig.label == "Matrix Eigenvalues"
    assert set(res_eig.answer.keys()) == {1, 3}
    assert ok_eig is True

    _, cls_vec, res_vec, _, ok_vec = _solve_matrix("eigenvectors [[2, 1], [1, 2]]")
    assert cls_vec.label == "Matrix Eigenvectors"
    assert len(res_vec.answer) == 2
    assert ok_vec is True


def test_matrix_arithmetic() -> None:
    _, cls, res, _, ok = _solve_matrix("[[1, 2], [3, 4]] * [[2, 0], [1, 2]] + [[1, 1], [1, 1]]")
    assert cls.label == "Matrix Arithmetic"
    assert res.answer == Matrix([[5, 5], [11, 9]])
    assert ok is True

    _, _, res_pow, _, ok_pow = _solve_matrix("[[1, 1], [0, 1]]^3")
    assert res_pow.answer == Matrix([[1, 3], [0, 1]])
    assert ok_pow is True


def test_matrix_linear_system_ax_equals_b() -> None:
    _, cls, res, _, ok = _solve_matrix("solve [[2, 1], [1, 3]] * x = [[5], [5]]")
    assert cls.label == "Matrix Linear System (Ax = b)"
    assert res.answer == Matrix([[2], [1]])
    assert ok is True


def test_bare_matrix_inspection_and_cli_box() -> None:
    output = solve_text("[[1, 2], [3, 4]]")
    assert "Detected : Matrix Inspection" in output
    assert "rank = 2" in output
    assert "┌" in output and "└" in output
    assert "Verified : True" in output


def test_non_square_det_rejected() -> None:
    with pytest.raises(ValueError, match="square matrix"):
        _solve_matrix("det [[1, 2, 3], [4, 5, 6]]")


def test_large_floating_point_matrix_eigenvalues_verified() -> None:
    output = solve_text("eigenvalues [[123.134,134.12434],[124451234.43,64465.5445]]")
    assert "Detected : Matrix Eigenvalues" in output
    assert "Verified : True" in output
    assert "123.134000" not in output

    _, _, _, _, ok_inv = _solve_matrix("inv [[1.5, 2.25], [3.1, 4.7]]")
    assert ok_inv is True

    _, _, _, _, ok_lin = _solve_matrix("solve [[2.5, 1.2], [1.1, 3.4]] * x = [[5.5], [4.2]]")
    assert ok_lin is True


def _rand_float_matrix(rng: random.Random, size: int, scale: float, diag_boost: float = 0.0) -> str:
    """Format a size×size matrix with random decimal values across varied scales."""
    rows: list[str] = []
    for r in range(size):
        cells: list[str] = []
        for c in range(size):
            val = rng.uniform(-scale, scale)
            if r == c and diag_boost:
                val += diag_boost * (1 if val >= 0 else -1)
            cells.append(f"{val:.4f}")
        rows.append("[" + ", ".join(cells) + "]")
    return "[" + ", ".join(rows) + "]"


def _rand_float_vector(rng: random.Random, size: int, scale: float) -> str:
    """Format a size×1 column vector with random decimal entries."""
    return "[" + ", ".join(f"[{rng.uniform(-scale, scale):.4f}]" for _ in range(size)) + "]"


def _build_200_random_matrix_cases() -> list[tuple[str, str]]:
    """Generate 200 seeded random floating-point matrix test cases across 6 operation families."""
    rng = random.Random(20261210)
    scales = (0.05, 5.0, 250.0, 50000.0, 1e6)
    cases: list[tuple[str, str]] = []

    for i in range(40):
        size = 2 if i < 25 else 3
        scale = scales[i % len(scales)]
        cases.append((f"eigenvalues {_rand_float_matrix(rng, size, scale)}", "Matrix Eigenvalues"))

    for i in range(20):
        scale = scales[i % len(scales)]
        cases.append((f"eigenvectors {_rand_float_matrix(rng, 2, scale)}", "Matrix Eigenvectors"))

    for i in range(30):
        size = 2 if i < 18 else 3
        scale = scales[i % len(scales)]
        mat = _rand_float_matrix(rng, size, scale, diag_boost=scale * 2.5)
        cases.append((f"inv {mat}", "Matrix Inverse"))

    for i in range(30):
        size = 2 if i < 18 else 3
        scale = scales[i % len(scales)]
        mat = _rand_float_matrix(rng, size, scale, diag_boost=scale * 2.5)
        vec = _rand_float_vector(rng, size, scale)
        cases.append((f"solve {mat} * x = {vec}", "Matrix Linear System (Ax = b)"))

    for i in range(40):
        size = 2 if i < 20 else 3
        scale = scales[i % len(scales)]
        mat = _rand_float_matrix(rng, size, scale)
        if i % 2 == 0:
            cases.append((f"det {mat}", "Matrix Determinant"))
        else:
            cases.append((f"trace {mat}", "Matrix Trace"))

    for i in range(40):
        size = 2 if i < 20 else 3
        scale = scales[i % len(scales)]
        m1 = _rand_float_matrix(rng, size, scale)
        m2 = _rand_float_matrix(rng, size, scale)
        if i % 2 == 0:
            cases.append((f"transpose {m1}", "Matrix Transpose"))
        else:
            cases.append((f"{m1} * {m2} + {m1}", "Matrix Arithmetic"))

    return cases


RANDOM_200_MATRIX_CASES = _build_200_random_matrix_cases()


def test_random_matrix_suite_has_200_cases() -> None:
    assert len(RANDOM_200_MATRIX_CASES) == 200


@pytest.mark.parametrize("raw_input,expected_label", RANDOM_200_MATRIX_CASES)
def test_200_random_float_matrix_cases(raw_input: str, expected_label: str) -> None:
    _, cls, _, exp_steps, ok = _solve_matrix(raw_input)
    assert cls.label == expected_label
    assert exp_steps.steps
    assert ok is True


def test_flat_1d_rhs_vector_in_solve_linear() -> None:
    output = solve_text("solve [[2, 1], [1, 3]] * x = [5, 5]")
    assert "x1 = 2" in output
    assert "x2 = 1" in output
    assert "Verified : True" in output


def test_empty_matrix_and_scalar_addition_raise_clear_errors() -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        solve_text("rref [[]]")
    with pytest.raises(ValueError, match="cannot be empty"):
        solve_text("det [[]]")
    with pytest.raises(ValueError, match="scalars can multiply"):
        solve_text("[[1, 2], [3, 4]] + 5")

