"""CPU tests for scripts/r1_eq22_cues.py (R1 cue overrides under the paper's Eq. 22 thresholds)."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from training.dataio import cue_override as co
from training.evaluation.threshold_calibration import (
    ThresholdFile,
    fit_class_thresholds,
    fit_severity_cutpoints,
)

_spec = importlib.util.spec_from_file_location(
    "r1_eq22_cues", Path(__file__).resolve().parents[1] / "scripts" / "r1_eq22_cues.py")
eq = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eq)

NAMES = ("Atelectasis", "Cardiomegaly", "No Finding")


@pytest.fixture
def setup(tmp_path, monkeypatch):
    import training.evaluation.view_keys as vk

    rng = np.random.default_rng(0)
    n, pl = 300, np.arange(0, 300, 2)
    p, y = rng.dirichlet(np.ones(3), (n, 3)), rng.integers(0, 3, (n, 3))
    l_probs = rng.dirichlet(np.ones(3), (2, len(pl), 3))
    A, B = np.array([[0.5, 1.0, 0.2]] * 2), rng.normal(size=(2, 3, 3)) * 0.1
    pl_row = np.full(n, -1)
    pl_row[pl] = np.arange(len(pl))
    r1 = np.stack([co.r1_probs(p[i], l_probs[:, j], A, B) for j, i in enumerate(pl)])
    cut = fit_severity_cutpoints(SimpleNamespace(probabilities=r1, labels=y[pl], pathology_names=NAMES))
    recipe = dict(keys=np.array([f"k{i}" for i in range(n)]), pl_row=pl_row, names=np.array(NAMES), l_probs=l_probs,
                  A=A, B=B, off_cut=np.zeros((3, 2)), r1_cut=np.array([cut[k] for k in NAMES]))
    for s in eq.SPLITS:
        np.savez(tmp_path / f"c_{s}.npz", **recipe)
    off = SimpleNamespace(probabilities=p, labels=y, pathology_names=NAMES, sample_keys=np.arange(n))
    ThresholdFile(fit_class_thresholds(off), {}).save(tmp_path / "off.json")
    monkeypatch.setattr(eq.ClassificationPredictions, "load", staticmethod(lambda _p: off))
    vmap = SimpleNamespace(groups=np.where(pl_row >= 0, vk.PL, "F1"), frontal_keys=np.arange(n))
    monkeypatch.setattr(vk.ViewMap, "load", staticmethod(lambda _p: vmap))
    monkeypatch.setattr(vk, "align", lambda a, b: np.arange(n))
    argv = ["--off", "x", "--view-map", "x", "--off-thresholds", str(tmp_path / "off.json"),
            "--out-prefix", str(tmp_path / "e")]
    for s in eq.SPLITS:
        argv += [f"--{s}", str(tmp_path / f"c_{s}.npz")]
    return SimpleNamespace(dir=tmp_path, argv=argv, off=off, recipe=recipe, r1=r1, pl=pl)


def test_recipe_is_copied_and_thresholds_are_eq22_on_val_pl(setup):
    assert eq.main(setup.argv) == 0
    want = fit_class_thresholds(SimpleNamespace(probabilities=setup.r1, labels=setup.off.labels[setup.pl],
                                                pathology_names=NAMES))
    for s in eq.SPLITS:
        ov = co.load_override(setup.dir / f"e_{s}.npz", "paper_thresholds")
        for k in ("keys", "pl_row", "l_probs", "A", "B"):
            assert np.array_equal(ov[k], setup.recipe[k])
        assert "r1_cut" not in ov
        assert np.allclose(ov["r1_thr"], eq.threshold_array(want, NAMES))
    assert json.loads((setup.dir / "e.json").read_text())["val_pl"] == len(setup.pl)
    with pytest.raises(SystemExit, match="overwrite"):
        eq.main(setup.argv)


def test_misaligned_predictions_are_refused(setup):
    setup.off.labels = setup.off.labels[::-1].copy()
    ThresholdFile(fit_class_thresholds(setup.off), {}).save(setup.dir / "off.json")
    with pytest.raises(SystemExit, match="not aligned"):
        eq.main(setup.argv)
    assert not (setup.dir / "e_val.npz").exists()


def test_wrong_off_threshold_file_is_refused(setup):
    d = json.loads((setup.dir / "off.json").read_text())
    d["thresholds"]["Atelectasis"]["positive"] += 0.1
    (setup.dir / "off.json").write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="not the Eq. 22 fit"):
        eq.main(setup.argv)
