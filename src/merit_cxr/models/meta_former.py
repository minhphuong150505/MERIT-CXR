"""META-Former / Q-Former lazy facade over vendored ``third_party/lavis``.

Preserves the exact 32-query BLIP-2 Q-Former architecture and SigLIP-style ITC
+ GradCache path without dragging LAVIS into Stage-2 native imports.
"""

from __future__ import annotations

from typing import Any

NUM_QUERY_TOKENS = 32


def load_blip2_qformer_class() -> type[Any]:
    """Lazily return ``Blip2Qformer`` from the vendored LAVIS fork."""
    from merit_cxr.runtime.lavis_bridge import ensure_lavis_on_path

    ensure_lavis_on_path()
    from model.lavis.models.blip2_models.blip2_qformer import Blip2Qformer

    return Blip2Qformer


def load_qformer_components() -> tuple[type[Any], type[Any]]:
    """Lazily return ``(BertConfig, BertLMHeadModel)`` for the Q-Former backbone."""
    from merit_cxr.runtime.lavis_bridge import ensure_lavis_on_path

    ensure_lavis_on_path()
    from model.lavis.models.blip2_models.Qformer import BertConfig, BertLMHeadModel

    return BertConfig, BertLMHeadModel
