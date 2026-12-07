"""Phase 2 tests: R1 fusion impact breakdown and lateral expert Grad-CAM."""

from __future__ import annotations

import pytest
from PIL import Image

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from merit_cxr.explainability.r1_impact import build_r1_fusion_impact  # noqa: E402
from merit_cxr.explainability.stage1_gradcam import (  # noqa: E402
    decode_heatmap_png_base64,
    explain_stage1_lateral,
)
from merit_cxr.models.fusion.r1 import r1_apply_params  # noqa: E402
from merit_cxr.schemas import CHEXPERT_FINDINGS, CLASS_NAMES  # noqa: E402


class _SyntheticLateralEncoder(torch.nn.Module):
    def __init__(self, embed_dim: int = 16):
        super().__init__()
        self.embed_dim = embed_dim

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        # [B, 3, 224, 224] -> [B, 50, D] (1 pooled + 49 spatial 7x7 patches)
        grid = torch.nn.functional.adaptive_avg_pool2d(pixels.float(), (7, 7))
        patches = grid.flatten(2).transpose(1, 2)  # [B, 49, 3]
        patches = patches.repeat(1, 1, self.embed_dim // 3 + 1)[..., : self.embed_dim]
        pooled = patches.mean(dim=1, keepdim=True)
        return torch.cat([pooled, patches], dim=1)


class _SyntheticLateralHead(torch.nn.Module):
    def __init__(self, embed_dim: int = 16):
        super().__init__()
        self.proj = torch.nn.Linear(embed_dim, 14 * 3)
        self.glob = torch.nn.Linear(embed_dim, 14 * 3)

    def forward(self, tokens: list[torch.Tensor], globals_: list[torch.Tensor]) -> torch.Tensor:
        patch_mean = tokens[0].mean(dim=1)
        out = self.proj(patch_mean) + 0.1 * self.glob(globals_[0])
        return out.view(tokens[0].shape[0], 14, 3)


def _uniform_probs(val: tuple[float, float, float]) -> np.ndarray:
    arr = np.tile(np.asarray(val, dtype=np.float64), (14, 1))
    return arr


def test_r1_fusion_impact_uses_exact_r1_outputs_and_deltas():
    p_frontal = _uniform_probs((0.70, 0.20, 0.10))
    p_lateral = _uniform_probs((0.10, 0.85, 0.05))
    # Set real R1 params on Pleural Effusion (index 10) so label flips negative -> positive.
    a = np.zeros((14, 1), dtype=np.float64)
    b = np.zeros((14, 3), dtype=np.float64)
    eff_idx = CHEXPERT_FINDINGS.index("Pleural Effusion")
    a[eff_idx, 0] = 1.5
    p_fused = r1_apply_params(p_frontal[None], [p_lateral[None]], a, b)[0]

    impact = build_r1_fusion_impact(p_frontal, p_lateral, p_fused)
    assert impact["available"] is True
    assert impact["method"] == "r1_log_prob_residual_stacking"
    assert len(impact["findings"]) == 14
    assert impact["num_label_changes"] == 1
    assert "not a causal" in impact["note"].lower()

    by_name = {item["name"]: item for item in impact["findings"]}
    eff = by_name["Pleural Effusion"]
    assert eff["frontal_label"] == "negative"
    assert eff["lateral_label"] == "positive"
    assert eff["fused_label"] == "positive"
    assert eff["label_changed"] is True
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        assert eff["frontal_probabilities"][cls_name] == pytest.approx(p_frontal[eff_idx, cls_idx])
        assert eff["lateral_probabilities"][cls_name] == pytest.approx(p_lateral[eff_idx, cls_idx])
        assert eff["fused_probabilities"][cls_name] == pytest.approx(p_fused[eff_idx, cls_idx])
        assert eff["delta_probabilities"][cls_name] == pytest.approx(
            p_fused[eff_idx, cls_idx] - p_frontal[eff_idx, cls_idx]
        )

    # Findings with a=0, b=0 stay bit-identical to frontal OFF.
    cardio = by_name["Cardiomegaly"]
    assert cardio["label_changed"] is False
    assert cardio["max_abs_delta"] == pytest.approx(0.0)


def test_r1_fusion_impact_rejects_invalid_shapes_or_nonfinite():
    p_ok = _uniform_probs((0.7, 0.2, 0.1))
    with pytest.raises(ValueError, match="shape"):
        build_r1_fusion_impact(p_ok[:13], p_ok, p_ok)
    p_bad = p_ok.copy()
    p_bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        build_r1_fusion_impact(p_bad, p_ok, p_ok)


def test_explain_stage1_lateral_generates_valid_gradcam_and_preserves_state():
    torch.manual_seed(11)
    encoder = _SyntheticLateralEncoder().eval()
    head0 = _SyntheticLateralHead().eval()
    head1 = _SyntheticLateralHead().eval()
    for mod in (encoder, head0, head1):
        for p in mod.parameters():
            p.requires_grad_(False)

    fold_calls = []
    lateral_models = [
        (
            encoder,
            [
                (lambda: fold_calls.append(0), head0),
                (lambda: fold_calls.append(1), head1),
            ],
        )
    ]

    image = Image.new("RGB", (400, 600), color=(90, 90, 90))
    # Draw a bright synthetic region in the upper-left so patches vary spatially.
    for x in range(150):
        for y in range(200):
            image.putpixel((x, y), (240, 240, 240))

    result = explain_stage1_lateral(
        lateral_models,
        image,
        finding="Pleural Effusion",
        target_class="positive",
        max_side=224,
        device=torch.device("cpu"),
    )
    assert fold_calls == [0, 1]
    assert result.view == "lateral"
    assert result.method == "grad_cam"
    assert result.finding == "Pleural Effusion"
    assert result.target_class == "positive"
    assert result.predicted_class in CLASS_NAMES
    # Portrait 400x600 -> aspect-preserving canvas (width=149, height=224).
    assert result.height == 224
    assert result.width == 149
    assert result.heatmap.shape == (224, 149)
    assert np.isfinite(result.heatmap).all()
    png = decode_heatmap_png_base64(result.heatmap_png_base64)
    assert png.size == (result.width, result.height)
    assert all(p.grad is None for p in head0.parameters())
    assert all(p.grad is None for p in head1.parameters())
    assert not encoder.training and not head0.training and not head1.training


def test_explain_stage1_lateral_rejects_unexpected_token_count():
    class _BadEncoder(torch.nn.Module):
        def forward(self, pixels):
            return torch.zeros(1, 30, 16)

    lateral_models = [(_BadEncoder().eval(), [(lambda: None, _SyntheticLateralHead().eval())])]
    with pytest.raises(ValueError, match="expected 50 tokens"):
        explain_stage1_lateral(
            lateral_models,
            Image.new("RGB", (224, 224)),
            finding="Edema",
            target_class="positive",
            device=torch.device("cpu"),
        )
