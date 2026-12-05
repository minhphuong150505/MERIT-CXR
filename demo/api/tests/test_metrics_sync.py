"""The static web pages carry their own copy of the numbers; it must equal the API's."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.metrics import METRICS

WEB_COPY = Path(__file__).resolve().parents[2] / "web" / "lib" / "metrics.json"


@pytest.mark.skipif(not WEB_COPY.exists(), reason="web app not present (e.g. inside the API image)")
def test_web_copy_matches_api():
    assert json.loads(WEB_COPY.read_text(encoding="utf-8")) == METRICS
