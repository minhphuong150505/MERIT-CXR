import numpy as np
import pytest

from merit_cxr.inference.live_model import load_r1_recipe
from merit_cxr.inference.view_guard import choose_thresholds, decide
from merit_cxr.schemas import CHEXPERT_FINDINGS


def test_r1_recipe_loads_only_calibration_in_canonical_order(tmp_path):
    recipe = tmp_path / "synthetic.npz"
    names = CHEXPERT_FINDINGS[::-1]
    a = np.arange(14)[None] / 10
    np.savez(recipe, names=names, A=a, B=np.zeros((1, 14, 3)),
             off_cut=np.tile([0.2, 0.8], (14, 1)),
             r1_cut=np.tile([0.1, 0.9], (14, 1)),
             keys=np.array([object()]))
    loaded = load_r1_recipe(recipe)
    np.testing.assert_allclose(loaded.a[0], a[0, ::-1])
    assert loaded.r1_cut["No Finding"] == pytest.approx((0.1, 0.9))


def test_view_guard_rejects_low_confidence_and_projects_validation_thresholds():
    assert decide([0.51, 0.48, 0.01], {"frontal": 0.9, "lateral": 0.9}) == "other"
    thresholds = choose_thresholds(
        [[0.98, 0.01, 0.01], [0.02, 0.97, 0.01], [0.60, 0.30, 0.10]],
        ["frontal", "lateral", "other"],
    )
    assert decide([0.60, 0.30, 0.10], thresholds) == "other"
    assert decide([0.98, 0.01, 0.01], thresholds) == "frontal"


def test_training_manifest_blocks_group_leakage(tmp_path):
    from merit_cxr.training.view_guard import read_manifest

    manifest = tmp_path / "views.csv"
    manifest.write_text("path,view,group,split\nsample-a.png,AP,one,train\nsample-b.png,LL,one,val\n")
    with pytest.raises(ValueError, match="crosses splits"):
        read_manifest(manifest)
