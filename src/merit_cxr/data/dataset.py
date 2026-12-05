"""Dataset abstractions for Stage-1 and Stage-2 training/inference."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from torch.utils.data import Dataset


class RecordDataset(Dataset):
    """Lightweight indexable dataset wrapping a list of Stage-2 study records."""

    def __init__(self, records: Sequence[dict[str, Any]]) -> None:
        self.records = list(records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.records[idx]


def build_mimic_cxr_dataset(**kwargs: Any) -> Any:
    """Lazy factory for the Stage-1 study-level MIMIC-CXR dataset (via LAVIS bridge)."""
    from merit_cxr.runtime.lavis_bridge import ensure_lavis_on_path

    ensure_lavis_on_path()
    from model.lavis.data.ReportDataset import MIMIC_CXR_Dataset

    return MIMIC_CXR_Dataset(**kwargs)
