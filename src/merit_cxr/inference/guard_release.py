"""Apply the same source-group holdout gate to either upload classifier."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

HOLDOUT_VIEWS = frozenset({"AP", "PA", "LATERAL", "OBLIQUE", "NON_CXR", "OTHER_RADIOGRAPH"})
POSITIVE_VIEWS = frozenset({"AP", "PA", "LATERAL"})
MAX_WRONG_ACCEPT_RATE = 0.01
MAX_MISSED_RATE = 0.10


def file_sha256(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as artifact:
        for block in iter(lambda: artifact.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def summarize_holdout(rows) -> dict:
    images = Counter()
    groups, wrong, missed = defaultdict(set), defaultdict(set), defaultdict(set)
    for view, group, expected, predicted in rows:
        if view == "LL":
            view = "LATERAL"
        images[view] += 1
        groups[view].add(group)
        if predicted != expected:
            if predicted != "other":
                wrong[view].add(group)
            if expected != "other":
                missed[view].add(group)
    return {
        view: {"images": images[view], "source_groups": len(groups[view]),
               "wrong_accept_sources": len(wrong[view]), "missed_sources": len(missed[view])}
        for view in images
    }


def _meets_wrong_accept_bound(groups: int, wrong: int) -> bool:
    # Invert the exact one-sided binomial test at the release limit.
    if wrong >= groups * MAX_WRONG_ACCEPT_RATE:
        return False
    log_probability = groups * math.log1p(-MAX_WRONG_ACCEPT_RATE)
    log_odds = math.log(MAX_WRONG_ACCEPT_RATE / (1 - MAX_WRONG_ACCEPT_RATE))
    tail = math.exp(log_probability)
    for event in range(1, wrong + 1):
        log_probability += math.log((groups - event + 1) / event) + log_odds
        tail += math.exp(log_probability)
    return tail <= 0.05


def passes_holdout(holdout, *, views=HOLDOUT_VIEWS) -> bool:
    if not isinstance(holdout, dict) or not views <= holdout.keys():
        return False
    for view in views:
        row = holdout[view]
        if not isinstance(row, dict):
            return False
        counts = tuple(row.get(name) for name in ("images", "source_groups", "wrong_accept_sources", "missed_sources"))
        if any(type(value) is not int for value in counts):
            return False
        images, groups, wrong, missed = counts
        if not (0 < groups <= images and 0 <= wrong <= groups and 0 <= missed <= groups):
            return False
        if not _meets_wrong_accept_bound(groups, wrong):
            return False
        if view in POSITIVE_VIEWS and missed / groups > MAX_MISSED_RATE:
            return False
    return True


def read_release_report(path: Path, *, schema_version: int, fingerprints: dict, views=HOLDOUT_VIEWS) -> dict:
    try:
        report = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise ValueError("View guard requires a readable holdout report") from error
    if not isinstance(report, dict) or report.get("schema_version") != schema_version or report.get("passed") is not True:
        raise ValueError("View guard requires a passing holdout report")
    if report.get("artifact_sha256") != fingerprints:
        raise ValueError("A calibrated guard artifact changed")
    if not passes_holdout(report.get("holdout"), views=views):
        raise ValueError("View guard holdout evidence does not meet the release criteria")
    return report
