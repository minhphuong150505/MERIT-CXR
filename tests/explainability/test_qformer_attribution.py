"""Phase 5 tests: Q-Former cross-attention capture and soft-token -> visual-patch -> X-ray mapping."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from merit_cxr.explainability.attention_capture import (  # noqa: E402
    SOURCE_QFORMER_SOFT_TOKEN,
    QFormerCrossAttentionUnavailable,
    VisualSpan,
    qformer_cross_attention,
)
from merit_cxr.explainability.projection import OriginalFrame  # noqa: E402
from merit_cxr.explainability.qformer_attribution import (  # noqa: E402
    attribute_qformer_sentence,
    capture_qformer_cross_attention,
    map_soft_tokens_to_visual_tokens,
    project_qformer_visual_attribution,
)
from merit_cxr.models.encoders.shared_tokens import SharedVisualTokens  # noqa: E402
from merit_cxr.models.mhcac.classifier import StreamLayout  # noqa: E402


class _FakeCrossAttention(torch.nn.Module):
    def __init__(self, num_heads: int = 2):
        super().__init__()
        self.num_heads = num_heads

    def forward(self, query_states, encoder_hidden_states, output_attentions=False):
        bsz, q_len, _ = query_states.shape
        v_len = encoder_hidden_states.shape[1]
        scores = torch.matmul(
            query_states[:, None, :, :],
            encoder_hidden_states[:, None, :, :].transpose(-1, -2),
        )
        probs = torch.softmax(scores, dim=-1).expand(bsz, self.num_heads, q_len, v_len)
        ctx = torch.matmul(probs.mean(dim=1), encoder_hidden_states)
        if output_attentions:
            return (ctx, probs, None)
        return (ctx, None)


class _FakeBertLayer(torch.nn.Module):
    def __init__(self, has_cross_attention: bool):
        super().__init__()
        self.has_cross_attention = has_cross_attention
        if has_cross_attention:
            self.crossattention = _FakeCrossAttention(num_heads=2)

    def forward(self, hidden_states, encoder_hidden_states, output_attentions=False):
        if self.has_cross_attention:
            out = self.crossattention(
                hidden_states, encoder_hidden_states, output_attentions=output_attentions
            )
            return out[0]
        return hidden_states


class _FakeQFormerBert(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Module()
        self.encoder.layer = torch.nn.ModuleList(
            [_FakeBertLayer(i % 2 == 0) for i in range(4)]
        )

    def forward(
        self,
        query_embeds,
        encoder_hidden_states,
        encoder_attention_mask=None,
        output_attentions=False,
        return_dict=True,
    ):
        hidden = query_embeds
        for layer in self.encoder.layer:
            hidden = layer(hidden, encoder_hidden_states, output_attentions=output_attentions)
        return type("Out", (), {"last_hidden_state": hidden})()


class _FakeStage1WithQFormer(torch.nn.Module):
    def __init__(self, num_queries: int = 32, dim: int = 8):
        super().__init__()
        self.query_tokens = torch.nn.Parameter(torch.randn(1, num_queries, dim))
        self.Qformer = torch.nn.Module()
        self.Qformer.bert = _FakeQFormerBert()

    def _qformer_tokens(self, shared: SharedVisualTokens) -> torch.Tensor:
        return shared.tokens


def test_qformer_cross_attention_without_weights_still_raises_unavailable():
    with pytest.raises(QFormerCrossAttentionUnavailable, match="not in the"):
        qformer_cross_attention()


def test_capture_qformer_cross_attention_captures_only_cross_layers_and_removes_hooks():
    torch.manual_seed(5)
    stage1 = _FakeStage1WithQFormer(num_queries=32, dim=8).eval()
    tokens = torch.randn(1, 26, 8)
    shared = SharedVisualTokens(
        tokens=tokens,
        spans={"biovil": slice(0, 16), "pubmedclip": slice(16, 21), "swin": slice(21, 26)},
    )

    captured = capture_qformer_cross_attention(stage1, shared)
    # 4 layers with cross-attention on layers 0 and 2 -> 2 cross-attention layers.
    assert tuple(captured.cross_attentions.shape) == (2, 2, 32, 26)
    assert torch.isfinite(captured.cross_attentions).all()
    assert tuple(captured.query_embeddings.shape) == (1, 32, 8)

    # Every forward hook must have been removed in finally.
    for layer in stage1.Qformer.bert.encoder.layer:
        if layer.has_cross_attention:
            assert len(layer.crossattention._forward_hooks) == 0


def test_soft_token_to_visual_patch_mapping_preserves_spatial_corner():
    # 32 soft tokens -> 16 biovil patches (4x4) + 5 pubmedclip (1 CLS + 2x2).
    # Soft token 7 attends exclusively to top-left biovil patch (index 0) and
    # pubmedclip CLS token (index 16).
    soft_attr = torch.zeros(32)
    soft_attr[7] = 1.0

    cross = torch.zeros(2, 2, 32, 21)
    cross[:, :, :, 15] = 1.0  # background soft tokens look at bottom-right
    cross[:, :, 7, :] = 0.0
    cross[:, :, 7, 0] = 0.75   # biovil top-left cell
    cross[:, :, 7, 16] = 0.25  # pubmedclip non-spatial CLS token

    visual_attr = map_soft_tokens_to_visual_tokens(soft_attr, cross)
    assert visual_attr.shape == (21,)
    assert float(visual_attr[0]) == pytest.approx(0.75)
    assert float(visual_attr[16]) == pytest.approx(0.25)
    assert float(visual_attr[15]) == pytest.approx(0.0)

    # Calling through qformer_cross_attention entry point returns the identical vector.
    via_entry = qformer_cross_attention(soft_attr, cross)
    assert torch.allclose(via_entry, visual_attr)

    # Project to original image frame: top-left quadrant must dominate, CLS mass reported separately.
    projected = project_qformer_visual_attribution(
        visual_attr,
        spans={"biovil": slice(0, 16), "pubmedclip": slice(16, 21)},
        stream_layouts={
            "biovil": StreamLayout(num_tokens=16, num_global_tokens=0),
            "pubmedclip": StreamLayout(num_tokens=5, num_global_tokens=1),
        },
        frame=OriginalFrame(448, 448),
        canvas_hw=(112, 112),
    )
    assert projected.validated is False
    assert projected.global_token_mass["pubmedclip"] == pytest.approx(0.25)
    assert projected.global_token_mass["biovil"] == pytest.approx(0.0)
    h, w = projected.heatmap.shape
    assert projected.heatmap[: h // 2, : w // 2].mean() > projected.heatmap[h // 2 :, w // 2 :].mean()


def test_end_to_end_qformer_sentence_attribution_chain():
    # Sequence length S=40: soft tokens at [2, 34), generated sentence tokens at [36, 39].
    seq_len = 40
    attn = torch.full((2, 2, seq_len, seq_len), 1e-4)
    # Generated sentence tokens [36, 37, 38] attend strongly to soft token index 5 (pos 7).
    for q_pos in (36, 37, 38):
        attn[:, :, q_pos, 2 + 5] = 0.95
    attn = attn / attn.sum(dim=-1, keepdim=True)

    # Soft token 5 attends exclusively to bottom-right biovil patch (index 15 of 4x4).
    cross = torch.full((2, 2, 32, 16), 1e-4)
    cross[:, :, 5, 15] = 1.0
    cross = cross / cross.sum(dim=-1, keepdim=True)

    span = VisualSpan(start=2, end=34, source=SOURCE_QFORMER_SOFT_TOKEN)
    result = attribute_qformer_sentence(
        medgemma_attention=attn,
        soft_token_span=span,
        query_positions=[36, 37, 38],
        cross_attentions=cross,
        spans={"biovil": slice(0, 16)},
        stream_layouts={"biovil": StreamLayout(num_tokens=16, num_global_tokens=0)},
        frame=OriginalFrame(448, 448),
        canvas_hw=(112, 112),
    )
    assert result.validated is False
    assert result.heatmap.shape == (112, 112)
    # Bottom-right quadrant must dominate top-left quadrant.
    assert result.heatmap[56:, 56:].max() > 0.9
    assert result.heatmap[56:, 56:].mean() > result.heatmap[:56, :56].mean() + 0.15
