"""The web app keeps a fallback copy of the illustrative cases; it must equal the API's."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.cases import get_case, list_cases

WEB_CASES = Path(__file__).resolve().parents[2] / "web" / "lib" / "cases.json"


@pytest.mark.skipif(
    not (WEB_CASES.parent).exists(),
    reason="web app not present (e.g. inside the API image)",
)
def test_web_cases_copy_matches_api():
    assert WEB_CASES.is_file(), f"missing synced web cases file {WEB_CASES}"
    expected = [
        get_case(summary.id).model_dump()  # type: ignore[union-attr]
        for summary in list_cases()
    ]
    assert json.loads(WEB_CASES.read_text(encoding="utf-8")) == expected
