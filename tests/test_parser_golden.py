"""Golden compatibility tests: the safe parser must match the old parser on existing inputs.

tests/data/parser_golden_corpus.json holds every expression that the 2,812 baseline
tests sent to the old parser, with the OLD parser's result (srepr) recorded once at
commit 549807d. Expected values never come from the new parser.

This catches unintended behaviour changes. It does not prove the old results were
mathematically right; tests/test_parser_grammar.py checks correctness independently.
"""

import json
from pathlib import Path

import pytest
from sympy import srepr

from mathbridge.parser.builder import parse_safe_expression

_DATA = json.loads((Path(__file__).parent / "data" / "parser_golden_corpus.json").read_text(encoding="utf-8"))
_CASES = _DATA["cases"]
_VALID = [case for case in _CASES if "expected_srepr" in case]
_INVALID = [case["input"] for case in _CASES if case.get("expected_error")]


def test_golden_corpus_is_complete() -> None:
    assert _DATA["meta"]["count"] == len(_CASES) == 1591
    assert len(_VALID) == 1588
    assert len(_INVALID) == 3


@pytest.mark.parametrize("case", _VALID, ids=[case["input"] for case in _VALID])
def test_safe_parser_matches_old_parser(case: dict) -> None:
    assert srepr(parse_safe_expression(case["input"])) == case["expected_srepr"]


@pytest.mark.parametrize("text", _INVALID)
def test_inputs_rejected_by_old_parser_are_still_rejected(text: str) -> None:
    with pytest.raises(ValueError):
        parse_safe_expression(text)
