"""Smoke test to confirm the project package and SymPy environment work."""

import sympy

import mathbridge


def test_environment_ready() -> None:
    assert hasattr(sympy, "__version__")
    assert mathbridge.__doc__ is not None
