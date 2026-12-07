"""Phase 1 tests: Stage-1 class-specific Grad-CAM, geometry projection, and state safety."""

from __future__ import annotations

import base64
from io import BytesIO

import pytest
from PIL import Image

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from merit_cxr.explainability.projection import (  # noqa: E402
    OriginalFrame,
    PadToSquareGeometry,
    Stage1CropGeometry,
    padded_square_map_in_original,
    stage1_map_in_original,
)
from merit_cxr.explainability.stage1_gradcam import (  # noqa: E402
    XAI_VERSION,
    decode_heatmap_png_base64,
    explain_stage1_frontal,
    render_heatmap_png_base64,
)
from merit_cxr.models.encoders.shared_tokens import SharedVisualTokens  # noqa: E402
from merit_cxr.models.mhcac.classifier import (  # noqa: E402
    AbnormalityClassificationModel,
    StreamLayout,
)
from merit_cxr.models.mhcac.explanation import (  # noqa: E402
    class_margin_score,
    class_specific_grad_cam,
)
from merit_cxr.schemas import CHEXPERT_FINDINGS, CLASS_NAMES  # noqa: E402


class _SyntheticStage1(torch.nn.Module):
    """Minimal Stage-1 wrapper using the real AbnormalityClassificationModel."""

    def __init__(self, *, embed_dim: int = 32, visual_dim: int = 32):
        super().__init__()
        self.visual_dim = visual_dim
        self.stream_layouts = {
            "biovil": StreamLayout(num_tokens=16, num_global_tokens=0),      # 4x4
            "pubmedclip": StreamLayout(num_tokens=5, num_global_tokens=1),   # 1 CLS + 2x2
            "swin": StreamLayout(num_tokens=5, num_global_tokens=1),         # 1 pool + 2x2
        }
        self.mhcac = AbnormalityClassificationModel(
            embed_dim=embed_dim,
            num_heads=4,
            num_abnormalities=14,
            num_classes=3,
            num_layers=2,
            num_commmon_tokens=14,
            visual_dim=visual_dim,
            num_text_teacher_layers=0,
            use_cnn=True,
            stream_layouts=self.stream_layouts,
        )
        self.explanation_streams = None

    def _encode_image_streams(self, image, apply_aug=False, **kwargs):
        dev = image.device
        # Deterministic image-dependent spatial features so image substitution changes CAMs.
        biovil_grid = torch.nn.functional.adaptive_avg_pool2d(image.float(), (4, 4))
        biovil_tok = biovil_grid.flatten(2).transpose(1, 2)  # [B, 16, C]
        biovil = biovil_tok.repeat(1, 1, self.visual_dim // biovil_tok.shape[-1] + 1)[
            ..., : self.visual_dim
        ]

        clip_src = kwargs.get("pubmedclip_image")
        clip_img = clip_src if clip_src is not None else image
        clip_grid = torch.nn.functional.adaptive_avg_pool2d(clip_img.float(), (2, 2))
        clip_tok = clip_grid.flatten(2).transpose(1, 2)  # [B, 4, C]
        clip_cls = clip_tok.mean(dim=1, keepdim=True)
        pubmed = torch.cat([clip_cls, clip_tok], dim=1)
        pubmed = pubmed.repeat(1, 1, self.visual_dim // pubmed.shape[-1] + 1)[
            ..., : self.visual_dim
        ]

        swin_src = kwargs.get("swin_image")
        swin_img = swin_src if swin_src is not None else image
        swin_grid = torch.nn.functional.adaptive_avg_pool2d(swin_img.float(), (2, 2))
        swin_tok = swin_grid.flatten(2).transpose(1, 2)
        swin_pool = swin_tok.mean(dim=1, keepdim=True)
        swin = torch.cat([swin_pool, swin_tok], dim=1)
        swin = swin.repeat(1, 1, self.visual_dim // swin.shape[-1] + 1)[
            ..., : self.visual_dim
        ]

        tokens = torch.cat([biovil, pubmed, swin], dim=1).to(dev)
        spans = {
            "biovil": slice(0, 16),
            "pubmedclip": slice(16, 21),
            "swin": slice(21, 26),
        }
        return SharedVisualTokens(tokens=tokens, spans=spans)

    def forward_logits(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        shared = self._encode_image_streams(
            inputs["image"],
            apply_aug=False,
            swin_image=inputs.get("swin_image"),
            pubmedclip_image=inputs.get("pubmedclip_image"),
        )
        return self.mhcac(shared, text_embeddings=None, labels=None)[0]


def _make_inputs(seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "image": torch.randn(1, 3, 64, 64, generator=g),
        "swin_image": torch.randn(1, 3, 32, 32, generator=g),
        "pubmedclip_image": torch.randn(1, 3, 32, 32, generator=g),
    }


# ---------------------------------------------------------------------------
# 1. Class-specific margin objective S_c = z_c - max_{j != c}(z_j)
# ---------------------------------------------------------------------------


def test_class_margin_score_matches_exact_formula_for_all_three_classes():
    logits = torch.zeros(1, 14, 3)
    logits[0, 5] = torch.tensor([-1.0, 2.5, 0.75])

    # negative (0): -1.0 - max(2.5, 0.75) = -3.5
    assert class_margin_score(logits, 5, "negative").item() == pytest.approx(-3.5)
    assert class_margin_score(logits, 5, 0).item() == pytest.approx(-3.5)
    # positive (1): 2.5 - max(-1.0, 0.75) = 1.75
    assert class_margin_score(logits, 5, "positive").item() == pytest.approx(1.75)
    assert class_margin_score(logits, 5, 1).item() == pytest.approx(1.75)
    # uncertain (2): 0.75 - max(-1.0, 2.5) = -1.75
    assert class_margin_score(logits, 5, "uncertain").item() == pytest.approx(-1.75)
    assert class_margin_score(logits, 5, 2).item() == pytest.approx(-1.75)


def test_class_margin_score_rejects_binary_or_invalid_inputs():
    with pytest.raises(ValueError, match="3 classes"):
        class_margin_score(torch.zeros(1, 14, 2), 0, "positive")
    with pytest.raises(ValueError, match="target_class"):
        class_margin_score(torch.zeros(1, 14, 3), 0, "present")
    with pytest.raises(ValueError, match="label_index"):
        class_margin_score(torch.zeros(1, 14, 3), 14, "positive")
    bad = torch.zeros(1, 14, 3)
    bad[0, 0, 1] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        class_margin_score(bad, 0, "positive")


def test_class_specific_grad_cam_differs_across_classes_and_rejects_bad_grid():
    activations = torch.tensor(
        [[[1.0, 0.2, 0.1], [0.1, 2.0, 0.3], [0.2, 0.1, 3.0], [0.5, 0.5, 0.5]]],
        requires_grad=True,
    )
    # Each class reads a different channel/spatial pattern.
    neg_logit = (activations[:, :, 0] * torch.tensor([[3.0, 0.1, 0.1, 0.1]])).sum(dim=1)
    pos_logit = (activations[:, :, 1] * torch.tensor([[0.1, 3.0, 0.1, 0.1]])).sum(dim=1)
    unc_logit = (activations[:, :, 2] * torch.tensor([[0.1, 0.1, 3.0, 0.1]])).sum(dim=1)
    finding_logits = torch.stack([neg_logit, pos_logit, unc_logit], dim=-1).unsqueeze(1)
    logits = finding_logits.expand(1, 14, 3)

    cam_neg = class_specific_grad_cam(logits, activations, (2, 2), 0, "negative", retain_graph=True)
    cam_pos = class_specific_grad_cam(logits, activations, (2, 2), 0, "positive", retain_graph=True)
    cam_unc = class_specific_grad_cam(logits, activations, (2, 2), 0, "uncertain", retain_graph=False)

    assert cam_neg.shape == (1, 2, 2)
    assert torch.isfinite(cam_neg).all()
    assert not torch.allclose(cam_pos, cam_neg)
    assert not torch.allclose(cam_pos, cam_unc)

    # Incompatible grid must be rejected, never silently reshaped.
    with pytest.raises(ValueError, match="does not match grid"):
        class_specific_grad_cam(logits, activations, (3, 3), 0, "positive")


# ---------------------------------------------------------------------------
# 2. PadToSquareGeometry (MedCLIP-Swin) & rotation-consistent projection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("size", [(800, 400), (400, 800), (448, 448), (120, 180)])
def test_pad_to_square_geometry_unpads_back_to_original_aspect_ratio(size):
    frame = OriginalFrame(*size)
    geom = PadToSquareGeometry.from_original(frame)
    canvas_hw = frame.canvas(max_side=224)

    # Put a hot spot strictly inside the unpadded top-left quadrant of the square.
    square = torch.zeros(224, 224, dtype=torch.float32)
    x0, y0, x1, y1 = geom.content_box_in_square(224)
    mid_x = int((x0 + x1) / 2)
    mid_y = int((y0 + y1) / 2)
    square[int(y0) : mid_y, int(x0) : mid_x] = 1.0

    projected = padded_square_map_in_original(square, geom, canvas_hw=canvas_hw)
    assert tuple(projected.shape) == canvas_hw
    assert torch.isfinite(projected).all()
    h, w = canvas_hw
    assert projected[: h // 2, : w // 2].mean() > projected[h // 2 :, w // 2 :].mean() + 0.5


def test_constant_map_stays_zero_without_fabrication():
    frame = OriginalFrame(600, 400)
    geom = PadToSquareGeometry.from_original(frame)
    projected = padded_square_map_in_original(torch.full((7, 7), 3.14), geom)
    assert torch.isfinite(projected).all()
    assert float(projected.abs().max()) == 0.0

    crop_geom = Stage1CropGeometry.from_original(frame)
    projected_crop = stage1_map_in_original(torch.full((14, 14), 2.5), crop_geom)
    assert float(projected_crop.abs().max()) == 0.0


def test_rotation_alignment_preserves_spatial_correspondence():
    # A portrait image (400x800) with a hot top-right corner, when rotated 90 deg CW
    # becomes landscape (800x400) with the hot corner in bottom-right.
    portrait = OriginalFrame(400, 800)
    landscape = OriginalFrame(800, 400)
    g_p = Stage1CropGeometry.from_original(portrait)
    g_l = Stage1CropGeometry.from_original(landscape)

    cam_p = torch.zeros(14, 14)
    cam_p[0:3, 11:14] = 1.0  # top-right in portrait crop
    # Rotating the 2D crop 90 deg clockwise (k=-1) places that spot at bottom-right.
    cam_l = torch.rot90(cam_p, k=-1, dims=(0, 1))

    map_p = stage1_map_in_original(cam_p, g_p, canvas_hw=portrait.canvas(200))
    map_l = stage1_map_in_original(cam_l, g_l, canvas_hw=landscape.canvas(200))
    assert map_p.shape == (200, 100)
    assert map_l.shape == (100, 200)
    # Peak in portrait is upper-right; peak in rotated landscape is lower-right.
    py, px = divmod(int(map_p.argmax()), map_p.shape[1])
    ly, lx = divmod(int(map_l.argmax()), map_l.shape[1])
    assert py < map_p.shape[0] // 2 and px > map_p.shape[1] // 2
    assert ly > map_l.shape[0] // 2 and lx > map_l.shape[1] // 2


# ---------------------------------------------------------------------------
# 3. End-to-end Stage-1 frontal explanation & state / prediction invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("finding", CHEXPERT_FINDINGS)
def test_explain_stage1_frontal_supports_all_14_findings(finding):
    torch.manual_seed(16)
    stage1 = _SyntheticStage1().eval()
    for p in stage1.parameters():
        p.requires_grad_(False)  # Production live_model freezes all Stage-1 parameters!

    inputs = _make_inputs(seed=1)
    result = explain_stage1_frontal(
        stage1,
        inputs,
        original_size=(640, 480),
        finding=finding,
        target_class="positive",
        max_side=224,
    )
    assert result.finding == finding
    assert result.target_class == "positive"
    assert result.predicted_class in CLASS_NAMES
    assert result.method == "grad_cam"
    assert result.view == "frontal"
    assert result.xai_version == XAI_VERSION
    assert 0.0 <= result.score <= 1.0
    assert np.isfinite(result.class_margin)
    # Aspect ratio 640x480 -> canvas 224x168 (width=224, height=168).
    assert (result.width, result.height) == (224, 168)
    assert result.heatmap.shape == (168, 224)
    assert np.isfinite(result.heatmap).all()
    assert float(result.heatmap.min()) >= 0.0
    assert float(result.heatmap.max()) <= 1.0 + 1e-6


@pytest.mark.parametrize("target_class", CLASS_NAMES)
def test_explain_stage1_frontal_supports_all_three_classes(target_class):
    torch.manual_seed(7)
    stage1 = _SyntheticStage1().eval()
    for p in stage1.parameters():
        p.requires_grad_(False)

    result = explain_stage1_frontal(
        stage1,
        _make_inputs(seed=2),
        original_size=(500, 700),
        finding="Pleural Effusion",
        target_class=target_class,
        max_side=224,
    )
    assert result.target_class == target_class
    assert (result.width, result.height) == (160, 224)
    assert result.heatmap_png_base64
    img = decode_heatmap_png_base64(result.heatmap_png_base64)
    assert img.size == (result.width, result.height)
    assert img.mode == "RGBA"


def test_explain_stage1_restores_model_state_and_preserves_predictions():
    torch.manual_seed(42)
    stage1 = _SyntheticStage1().eval()
    for p in stage1.parameters():
        p.requires_grad_(False)
    inputs = _make_inputs(seed=3)

    with torch.inference_mode():
        before = stage1.forward_logits(inputs).clone()

    _ = explain_stage1_frontal(
        stage1,
        inputs,
        original_size=(512, 512),
        finding="Cardiomegaly",
        target_class="positive",
        max_side=224,
    )

    assert not stage1.training
    assert not stage1.mhcac.training
    assert stage1.mhcac.capture_streams is False
    assert stage1.mhcac._last_cam_streams is None
    assert all(p.grad is None for p in stage1.parameters())
    assert all(not p.requires_grad for p in stage1.parameters())

    with torch.inference_mode():
        after = stage1.forward_logits(inputs).clone()
    assert torch.equal(before, after)


def test_explain_stage1_cleans_up_state_on_failure():
    stage1 = _SyntheticStage1().eval()

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated mhcac failure")

    stage1.mhcac.forward = _boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="simulated mhcac failure"):
        explain_stage1_frontal(
            stage1,
            _make_inputs(),
            original_size=(448, 448),
            finding="Edema",
            target_class="positive",
        )
    assert stage1.mhcac.capture_streams is False
    assert stage1.mhcac._last_cam_streams is None


def test_explain_stage1_sanity_image_substitution_and_weight_randomization():
    torch.manual_seed(99)
    stage1 = _SyntheticStage1().eval()
    for p in stage1.parameters():
        p.requires_grad_(False)

    # Pick a (finding, target_class) pair that yields non-zero positive CAM sensitivity
    # on input A so both image substitution and weight randomization are non-vacuous.
    inputs_a = _make_inputs(seed=10)
    chosen = None
    for finding in CHEXPERT_FINDINGS:
        for cls in CLASS_NAMES:
            candidate = explain_stage1_frontal(
                stage1,
                inputs_a,
                original_size=(448, 448),
                finding=finding,
                target_class=cls,
                max_side=112,
            )
            if float(candidate.heatmap.max()) > 0.0:
                chosen = (finding, cls, candidate)
                break
        if chosen is not None:
            break
    assert chosen is not None, "expected at least one finding/class with positive Grad-CAM"
    finding, cls, res_a = chosen

    res_b = explain_stage1_frontal(
        stage1,
        _make_inputs(seed=20),
        original_size=(448, 448),
        finding=finding,
        target_class=cls,
        max_side=112,
    )
    assert not np.allclose(res_a.heatmap, res_b.heatmap)

    # Randomize classifier head weights -> explanation must change.
    with torch.no_grad():
        for p in stage1.mhcac.classifiers.parameters():
            p.normal_(0.0, 1.0)
    res_rand = explain_stage1_frontal(
        stage1,
        inputs_a,
        original_size=(448, 448),
        finding=finding,
        target_class=cls,
        max_side=112,
    )
    assert not np.allclose(res_a.heatmap, res_rand.heatmap)


def test_render_heatmap_png_base64_rejects_nonfinite_and_handles_zero_map():
    zero_b64 = render_heatmap_png_base64(np.zeros((32, 48), dtype=np.float32))
    img = Image.open(BytesIO(base64.b64decode(zero_b64)))
    assert img.size == (48, 32)
    assert img.mode == "RGBA"
    assert np.asarray(img)[..., 3].max() == 0

    bad = np.zeros((16, 16), dtype=np.float32)
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        render_heatmap_png_base64(bad)
