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
        "split": "MIMIC-CXR test, n = 2,800 valid FINDINGS",
        "protocol": "beam 4 / length penalty 2.0",
        "columns": [
            {"key": "BLEU-1", "label": "BLEU-1", "decimals": 3},
            {"key": "BLEU-4", "label": "BLEU-4", "decimals": 3},
            {"key": "METEOR", "label": "METEOR", "decimals": 3},
            {"key": "ROUGE-L", "label": "ROUGE-L", "decimals": 3},
            {"key": "CIDEr", "label": "CIDEr", "decimals": 3},
            {
                "key": "BERTScore",
                "label": "BERTScore (distilroberta-base, rescaled)",
                "decimals": 3,
            },
            {"key": "CheXbert Micro F1-14", "label": "CheXbert Micro F1-14", "decimals": 3},
            {
                "key": "CheXbert Macro F1-14*",
                "label": "CheXbert Macro F1-14 (*paper uses CheXpert labeler)",
                "decimals": 3,
            },
            {"key": "CheXbert Micro F1-5", "label": "CheXbert Micro F1-5", "decimals": 3},
            {"key": "CheXbert Macro F1-5", "label": "CheXbert Macro F1-5", "decimals": 3},
        ],
        "rows": [
            {
                "model": "META-CXR (Paper)",
                "values": {
                    "BLEU-1": 0.390,
                    "BLEU-4": 0.102,
                    "METEOR": 0.173,
                    "ROUGE-L": 0.280,
                    "CIDEr": 0.291,
                    "BERTScore": 0.426,
                    "CheXbert Micro F1-14": None,
                    "CheXbert Macro F1-14*": 0.428,
                    "CheXbert Micro F1-5": None,
                    "CheXbert Macro F1-5": None,
                },
            },
            {
                "model": "(A) Paper Inputs (a_paper_inputs)",
                "values": {
                    "BLEU-1": 0.363,
                    "BLEU-4": 0.100,
                    "METEOR": 0.143,
                    "ROUGE-L": 0.268,
                    "CIDEr": 0.160,
                    "BERTScore": 0.371,
                    "CheXbert Micro F1-14": 0.493,
                    "CheXbert Macro F1-14*": 0.318,
                    "CheXbert Micro F1-5": 0.543,
                    "CheXbert Macro F1-5": 0.475,
                },
            },
            {
                "model": "(A+R1) Paper Inputs + R1 Cues (a_paper_r1)",
                "values": {
                    "BLEU-1": 0.371,
                    "BLEU-4": 0.104,
                    "METEOR": 0.145,
                    "ROUGE-L": 0.269,
                    "CIDEr": 0.146,
                    "BERTScore": 0.375,
                    "CheXbert Micro F1-14": 0.499,
                    "CheXbert Macro F1-14*": 0.324,
                    "CheXbert Micro F1-5": 0.548,
                    "CheXbert Macro F1-5": 0.480,
                },
            },
            {
                "model": "(B) OFF + Context (b_off_context)",
                "values": {
                    "BLEU-1": 0.441,
                    "BLEU-4": 0.195,
                    "METEOR": 0.193,
                    "ROUGE-L": 0.357,
                    "CIDEr": 0.431,
                    "BERTScore": 0.469,
                    "CheXbert Micro F1-14": 0.556,
                    "CheXbert Macro F1-14*": 0.427,
                    "CheXbert Micro F1-5": 0.599,
                    "CheXbert Macro F1-5": 0.536,
                },
            },
            {
                "model": "(C) MERIT-CXR Full (c_r1_context)",
                "values": {
                    "BLEU-1": 0.442,
                    "BLEU-4": 0.196,
                    "METEOR": 0.194,
                    "ROUGE-L": 0.358,
                    "CIDEr": 0.437,
                    "BERTScore": 0.471,
                    "CheXbert Micro F1-14": 0.565,
                    "CheXbert Macro F1-14*": 0.427,
                    "CheXbert Micro F1-5": 0.607,
                    "CheXbert Macro F1-5": 0.536,
                },
            },
        ],
        "caveat": (
            "Non-equivalent comparison with META-CXR: (B) and (C) condition Stage 2 on clinical "
            "indication and prior study FINDINGS, whereas META-CXR does not. Under the paper's "
            "input configuration (A, A+R1) without clinical context, our MedGemma 4B run scores lower "
            "than the published META-CXR numbers. Do not interpret (C) vs. META-CXR as proof of a "
            "stronger visual channel. One seed each."
        ),
        "footnote": (
            "*Paper uses the CheXpert labeler; MERIT-CXR uses CheXbert (f1chexbert), so Macro "
            "F1-14 is an approximate comparison."
        ),
    },
    "stage2_ablation": {
        "title": "Paired Ablation Breakdown",
        "subtitle": "n = 2,800 · Seed Noise Band: BERTScore 0.0054, CheXbert Micro F1-14 0.0192",
        "rows": [
            {
                "comparison": "Stage-2 change bundle (B − A)",
                "bertscore_delta": "+0.098 [+0.092, +0.104]",
                "chexbert_micro_f1_14_delta": "+0.063 [+0.052, +0.074]",
                "conclusion": "Clear gain, far above seed noise (measured as a bundle)",
            },
            {
                "comparison": "Adding R1 cues (C − B)",
                "bertscore_delta": "+0.002 [-0.001, +0.005]",
                "chexbert_micro_f1_14_delta": "+0.008 [+0.001, +0.016]",
                "conclusion": "Within single-seed noise band; not claimed as an NLG improvement",
            },
            {
                "comparison": "Adding R1 cues without context (A+R1 − A)",
                "bertscore_delta": "+0.004 [+0.001, +0.007]",
                "chexbert_micro_f1_14_delta": "+0.006 [-0.001, +0.014]",
                "conclusion": "Within single-seed noise band; not claimed as an NLG improvement",
            },
        ],
    },
}
