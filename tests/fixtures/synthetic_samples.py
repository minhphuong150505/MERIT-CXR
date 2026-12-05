"""Synthetic-only test fixtures for MERIT-CXR.

Contains ZERO MIMIC-CXR patient data, identifiers, images, or report text.
"""

from __future__ import annotations

import numpy as np

from merit_cxr.schemas import CHEXPERT_FINDINGS, ClassificationPredictions


def make_synthetic_predictions(
    n_samples: int = 60,
    *,
    seed: int = 42,
    missing_rows: tuple[int, ...] = (0,),
) -> ClassificationPredictions:
    """Create deterministic synthetic 3-class predictions over the 14 CheXpert findings."""
    rng = np.random.default_rng(seed)
    num_findings = len(CHEXPERT_FINDINGS)
    logits = rng.normal(loc=0.0, scale=1.2, size=(n_samples, num_findings, 3))
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs = exp / exp.sum(axis=-1, keepdims=True)
    labels = rng.choice([0, 1, 2], size=(n_samples, num_findings), p=[0.65, 0.25, 0.10]).astype(
        np.int64
    )
    for row in missing_rows:
        labels[row, :] = -1
    keys = np.asarray([f"syn_{i:04d}" for i in range(n_samples)], dtype="U")
    return ClassificationPredictions(
        labels=labels,
        probabilities=probs,
        logits=logits,
        pathology_names=CHEXPERT_FINDINGS,
        sample_keys=keys,
    )
