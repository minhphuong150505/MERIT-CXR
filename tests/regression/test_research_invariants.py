"""Regression tests locking MERIT-CXR non-negotiable research invariants."""

from __future__ import annotations

import pytest

from merit_cxr.runtime.config import find_repo_root, load_yaml_config
from merit_cxr.schemas import CHEXPERT_FINDINGS, CLASS_NAMES, PAPER_FIVE_FINDINGS
from merit_cxr.training.grad_cache import GradCacheConfig

REPO = find_repo_root()


def test_canonical_label_and_class_order():
    assert CLASS_NAMES == ("negative", "positive", "uncertain")
    assert len(CHEXPERT_FINDINGS) == 14
    assert CHEXPERT_FINDINGS[0] == "No Finding"
    assert CHEXPERT_FINDINGS[-1] == "Support Devices"
    assert PAPER_FIVE_FINDINGS == (
        "Atelectasis",
        "Cardiomegaly",
        "Consolidation",
        "Edema",
        "Pleural Effusion",
    )


def test_experiment_presets_reproduce_published_configurations():
    a = load_yaml_config(REPO / "configs/experiments/a_paper_inputs.yaml")
    assert a["experiment"]["uses_r1"] is False
    assert a["experiment"]["uses_view_fusion"] is False
    assert a["experiment"]["uses_clinical_context"] is False
    assert a["stage1"]["multi_view"] is False
    assert a["stage2"]["prompt_style"] == "paper"
    assert a["stage2"]["cue_rule"] == "paper_thresholds"
    assert a["stage2"]["train_cues"] == "predicted"
    assert a["stage2"]["lr"] == pytest.approx(1.0e-4)
    assert a["stage2"]["lora_rank"] == 8 and a["stage2"]["lora_alpha"] == 16

    b = load_yaml_config(REPO / "configs/experiments/b_off_context.yaml")
    assert b["experiment"]["uses_r1"] is False
    assert b["experiment"]["uses_clinical_context"] is True
    assert b["stage2"]["prompt_style"] == "paper_context"
    assert b["stage2"]["cue_rule"] == "cutpoints"
    assert b["stage2"]["train_cues"] == "oracle_mix"
    assert b["stage2"]["train_cue_model_share"] == pytest.approx(0.2)
    assert b["stage2"]["lr"] == pytest.approx(3.0e-4)
    assert b["stage2"]["r1_cue_override"] is False

    c = load_yaml_config(REPO / "configs/experiments/c_r1_context.yaml")
    assert c["experiment"]["uses_r1"] is True
    assert c["experiment"]["uses_view_fusion"] is False
    assert c["stage1"]["multi_view"] is False
    assert c["stage2"]["r1_cue_override"] is True
    assert c["stage2"]["prompt_style"] == "paper_context"

    vf = load_yaml_config(REPO / "configs/experiments/view_fusion.yaml")
    assert vf["experiment"]["uses_view_fusion"] is True
    assert vf["experiment"]["uses_r1"] is False
    assert vf["stage1"]["multi_view"] is True


def test_gradcache_config_invariants():
    gc = GradCacheConfig(batch_size=128, chunk_size=32)
    assert gc.enabled is True
    assert gc.num_chunks == 4
    assert GradCacheConfig(batch_size=128, chunk_size=0).enabled is False


def test_no_circular_import_between_classification_and_calibration():
    import ast

    cls_src = (REPO / "src/merit_cxr/evaluation/classification.py").read_text(encoding="utf-8")
    cal_src = (REPO / "src/merit_cxr/cues/calibrate.py").read_text(encoding="utf-8")
    rules_src = (REPO / "src/merit_cxr/cues/rules.py").read_text(encoding="utf-8")

    def imported_modules(src: str) -> set[str]:
        tree = ast.parse(src)
        mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                mods.add(node.module)
        return mods

    assert "merit_cxr.cues.calibrate" not in imported_modules(cls_src)
    assert not any(m.startswith("merit_cxr.evaluation") for m in imported_modules(rules_src))
    assert "merit_cxr.cues.rules" in imported_modules(cal_src)
