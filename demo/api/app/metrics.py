"""Benchmark numbers shown on the demo site.

Copied verbatim from the project's reported results (CLAUDE.md, D-030 / D-031). Do not edit a
number here without changing the source record first. ``demo/web/lib/metrics.json`` carries the
same data for the static pages; ``decimals`` is how many places
the source reports, so 0.390 is shown as 0.390, not 0.39; ``tests/test_metrics_sync.py`` fails if the two drift apart.
"""

from __future__ import annotations

METRICS: dict = {
    "stage1": {
        "title": "Stage 1 — three-class classification",
        "split": "MIMIC-CXR test, n = 3,269",
        "protocol": "argmax over Negative / Positive / Uncertain (the META-CXR paper's protocol)",
        "columns": [
            {"key": "wP", "label": "Weighted precision", "decimals": 3},
            {"key": "wR", "label": "Weighted recall", "decimals": 3},
            {"key": "wF1", "label": "Weighted F1", "decimals": 3},
            {"key": "F1-5", "label": "Mean F1, 5 findings", "decimals": 3},
        ],
        "rows": [
            {"model": "OFF (baseline)", "values": {"wP": 0.846, "wR": 0.781, "wF1": 0.774, "F1-5": 0.656}},
            {
                "model": "OFF + R1 (MERIT-CXR)",
                "values": {"wP": 0.838, "wR": 0.801, "wF1": 0.793, "F1-5": 0.692},
            },
        ],
        "caveat": (
            "wF1 +0.0190 [+0.0171, +0.0209] vs OFF; mostly a precision-for-recall shift; "
            "pooled AUROC does not rise."
        ),
    },
    "stage2": {
        "title": "Stage 2 — FINDINGS report generation",
        "split": "MIMIC-CXR test, n = 2,800",
        "protocol": "beam 4 / length penalty 2",
        "columns": [
            {"key": "BLEU-1", "label": "BLEU-1", "decimals": 3},
            {"key": "BLEU-4", "label": "BLEU-4", "decimals": 3},
            {"key": "METEOR", "label": "METEOR", "decimals": 3},
            {"key": "ROUGE-L", "label": "ROUGE-L", "decimals": 3},
            {"key": "CIDEr", "label": "CIDEr", "decimals": 3},
            {"key": "BERTScore", "label": "BERTScore", "decimals": 3},
            {"key": "CheXbert micro F1-14", "label": "CheXbert micro F1-14", "decimals": 4},
        ],
        "rows": [
            {
                "model": "META-CXR paper (reported)",
                "values": {
                    "BLEU-1": 0.390,
                    "BLEU-4": 0.102,
                    "METEOR": 0.173,
                    "ROUGE-L": 0.280,
                    "CIDEr": 0.291,
                    "BERTScore": 0.426,
                    "CheXbert micro F1-14": None,
                },
            },
            {
                "model": "MERIT-CXR main pipeline",
                "values": {
                    "BLEU-1": 0.442,
                    "BLEU-4": 0.196,
                    "METEOR": 0.194,
                    "ROUGE-L": 0.358,
                    "CIDEr": 0.437,
                    "BERTScore": 0.471,
                    "CheXbert micro F1-14": 0.5645,
                },
            },
        ],
        "caveat": (
            "Not the paper's conditions — MERIT-CXR also reads the indication and the previous "
            "study's FINDINGS. One seed."
        ),
    },
}
