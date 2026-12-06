"""Synthetic CPU unit tests for thesis result-generation scripts (2026-12-06)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
matplotlib = pytest.importorskip("matplotlib")

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "eval" / "thesis_results_20261206" / "scripts"

FINDINGS = (
    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
)


def _load_script(name: str):
    path = SCRIPTS_DIR / name
    assert path.is_file(), f"Missing script: {path}"
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generate_algorithm1_outputs(tmp_path: Path) -> None:
    mod = _load_script("generate_algorithm1.py")
    rc = mod.main(["--out-dir", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "algorithm1_merit_cxr.tex").is_file()
    assert (tmp_path / "algorithm1_merit_cxr.md").is_file()
    assert (tmp_path / "algorithm1_merit_cxr.png").is_file()
    assert (tmp_path / "algorithm1_merit_cxr.pdf").is_file()
    md = (tmp_path / "algorithm1_merit_cxr.md").read_text(encoding="utf-8")
    assert "R1" in md and "MedGemma" in md and "MHCAC" in md


def test_generate_table1_dataset_synthetic(tmp_path: Path) -> None:
    mod = _load_script("generate_table1_dataset.py")

    v2 = tmp_path / "v2"
    v3 = tmp_path / "v3"
    v2.mkdir()
    v3.mkdir()
    chex_rows = []
    for split_name, study_offset in (("train", 100), ("val", 200), ("test", 300)):
        rows_v2 = []
        rows_v3 = []
        for idx in range(6):
            sid = study_offset + idx
            subj = 1000 + sid
            # Even studies have PA + LATERAL (PL), odd have AP only
            views = ["PA", "LATERAL"] if idx % 2 == 0 else ["AP"]
            for v_i, vp in enumerate(views):
                row = {
                    "subject_id": subj,
                    "study_id": sid,
                    "dicom_id": f"d_{sid}_{v_i}",
                    "split": split_name,
                    "ViewPosition": vp,
                    "target_valid": idx < 5,
                    "has_chexpert_label": True,
                }
                rows_v2.append(row)
                row_v3 = dict(row)
                row_v3["target_valid"] = idx < 4
                rows_v3.append(row_v3)
            chex = {"subject_id": subj, "study_id": sid}
            for f_i, finding in enumerate(FINDINGS):
                if finding == "No Finding":
                    chex[finding] = 1.0 if idx == 0 else np.nan
                else:
                    chex[finding] = [1.0, 0.0, -1.0, np.nan][(idx + f_i) % 4]
            chex_rows.append(chex)
        pd.DataFrame(rows_v2).to_csv(v2 / f"{split_name}.csv", index=False)
        pd.DataFrame(rows_v3).to_csv(v3 / f"{split_name}.csv", index=False)

    chex_csv = tmp_path / "chexpert.csv"
    pd.DataFrame(chex_rows).to_csv(chex_csv, index=False)

    out_dir = tmp_path / "out"
    rc = mod.main([
        "--v2-dir", str(v2),
        "--v3-dir", str(v3),
        "--chexpert-csv", str(chex_csv),
        "--out-dir", str(out_dir),
    ])
    assert rc == 0
    summary = json.loads((out_dir / "table1_summary.json").read_text(encoding="utf-8"))
    assert summary["splits"]["train"]["studies"] == 6
    assert summary["splits"]["train"]["pl_studies"] == 3
    assert summary["splits"]["train"]["stage2_valid_studies"] == 4
    assert summary["labels"]["No Finding"]["ignore"]["train"]["neg"] == 0
    assert (out_dir / "table1_dataset_views.md").is_file()
    assert (out_dir / "table1_label_distribution.md").is_file()
    assert (out_dir / "table1_view_and_label_distribution.png").is_file()


def test_generate_table2_3_stage2_synthetic(tmp_path: Path) -> None:
    mod = _load_script("generate_table2_3_stage2.py")

    def _write_score_dir(name: str, run_key: str, b1: float, b4: float, bs: float, mf1: float) -> Path:
        d = tmp_path / name
        d.mkdir(parents=True)
        pp = {
            "runs": {
                run_key: {
                    "BLEU-1": b1,
                    "BLEU-2": b1 - 0.1,
                    "BLEU-3": b1 - 0.15,
                    "BLEU-4": b4,
                    "METEOR": 0.18,
                    "ROUGE-L": 0.31,
                    "CIDEr": 0.35,
                    "BERTScore": bs,
                    "n": 2800,
                }
            },
            "paired": {},
        }
        ce = {
            "runs": {
                run_key: {
                    "macro_precision_14": 0.50,
                    "macro_recall_14": 0.40,
                    "macro_f1_14": mf1,
                    "micro_f1_14": mf1 + 0.12,
                    "macro_f1_5": mf1 + 0.10,
                    "micro_f1_5": mf1 + 0.15,
                    "n": 2800,
                }
            },
            "paired": {},
        }
        (d / "paper_protocol.json").write_text(json.dumps(pp), encoding="utf-8")
        (d / "ce_chexbert.json").write_text(json.dumps(ce), encoding="utf-8")
        return d

    d_a = _write_score_dir("a", "PAPERbeam", 0.363, 0.100, 0.371, 0.318)
    d_ar1 = _write_score_dir("ar1", "PAPERR1beam", 0.371, 0.104, 0.375, 0.324)
    d_b = _write_score_dir("b", "OFFCTXbeam", 0.441, 0.195, 0.469, 0.427)
    d_c = _write_score_dir("c", "MAINbeam", 0.442, 0.196, 0.471, 0.427)

    out_dir = tmp_path / "out"
    rc = mod.main([
        "--paper-score-dir", str(d_a),
        "--paperr1-score-dir", str(d_ar1),
        "--offctx-score-dir", str(d_b),
        "--main-score-dir", str(d_c),
        "--out-dir", str(out_dir),
    ])
    assert rc == 0
    assert (out_dir / "table2_nlp_metrics.md").is_file()
    assert (out_dir / "table3_clinical_metrics.md").is_file()
    assert (out_dir / "table2_3_stage2_comparison.png").is_file()
    t2 = (out_dir / "table2_nlp_metrics.md").read_text(encoding="utf-8")
    assert "0.442" in t2 and "0.196" in t2


def test_generate_stage1_roc_and_table_a1_synthetic(tmp_path: Path) -> None:
    mod = _load_script("generate_stage1_roc_and_table_a1.py")

    rng = np.random.default_rng(7)
    n, f = 120, 14
    labels = rng.choice([0, 1, 2], size=(n, f), p=[0.7, 0.2, 0.1]).astype(np.int64)
    # No Finding has no Uncertain labels (like MIMIC-CXR)
    labels[:, 0] = rng.choice([0, 1], size=n, p=[0.75, 0.25])
    is_pl = np.zeros(n, dtype=bool)
    is_pl[:60] = True

    def _make_probs(signal_strength: float) -> np.ndarray:
        logits = rng.normal(0.0, 0.6, size=(n, f, 3))
        for i in range(n):
            for j in range(f):
                logits[i, j, labels[i, j]] += signal_strength
        logits -= logits.max(axis=-1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=-1, keepdims=True)

    p_off = _make_probs(1.0)
    p_r1 = np.stack([p_off.copy() for _ in range(3)], axis=0)
    for s in range(3):
        p_better = _make_probs(1.5)
        p_r1[s, is_pl] = p_better[is_pl]

    arms_path = tmp_path / "arms_test.npz"
    np.savez(
        arms_path,
        sample_keys=np.array([f"k_{i:04d}" for i in range(n)]),
        labels=labels,
        pathology_names=np.array(FINDINGS),
        is_pl=is_pl,
        off_probabilities=p_off,
        r1_probabilities=p_r1,
        off_decisions=np.argmax(p_off, axis=-1),
        r1_decisions=np.argmax(p_r1, axis=-1),
        scored_split=np.array("test"),
    )

    out_dir = tmp_path / "out"
    rc = mod.main([
        "--arms-npz", str(arms_path),
        "--out-dir", str(out_dir),
        "--boot", "50",
    ])
    assert rc == 0
    assert (out_dir / "figure5_auroc_curves_off_r1.png").is_file()
    assert (out_dir / "figure5_auroc_curves_off.png").is_file()
    assert (out_dir / "table_a1_per_observation.md").is_file()
    assert (out_dir / "table_a1_per_observation.csv").is_file()
    assert (out_dir / "table_a1_per_observation.tex").is_file()
    assert (out_dir / "figure_a1_r1_per_finding_delta.png").is_file()

    data = json.loads((out_dir / "table_a1_per_observation.json").read_text(encoding="utf-8"))
    assert len(data["rows"]) == 14
    # Because R1 has stronger signal on PL, mean delta AP-P on PL should be positive
    mean_delta = np.mean([r["delta_ap_p_pl"] for r in data["rows"]])
    assert mean_delta > 0.0
    # Verify non-PL invariance check passed
    assert data["n_total"] == n
    assert data["n_pl"] == 60


def test_generate_figure6_render_synthetic(tmp_path: Path) -> None:
    from PIL import Image

    mod = _load_script("generate_figure6_qualitative.py")
    front = tmp_path / "front.png"
    lat = tmp_path / "lat.png"
    Image.fromarray(np.full((64, 64), 120, dtype=np.uint8)).save(front)
    Image.fromarray(np.full((64, 64), 100, dtype=np.uint8)).save(lat)
    cases = [
        {
            "front_path": front,
            "front_vp": "PA",
            "lat_path": lat,
            "lat_vp": "LATERAL",
            "ref": "Synthetic reference report noting pleural effusion and cardiomegaly.",
            "gen_a": "Synthetic baseline report without lateral view context.",
            "gen_c": "Synthetic full report noting pleural effusion and cardiomegaly.",
            "gt_pos": ["Cardiomegaly", "Pleural Effusion"],
            "gt_unc": [],
            "a_pos": ["Cardiomegaly"],
            "a_unc": [],
            "c_pos": ["Cardiomegaly", "Pleural Effusion"],
            "c_unc": [],
        }
    ]
    heatmaps = [np.linspace(0.0, 1.0, 256 * 256).reshape(256, 256)]
    out_png = tmp_path / "fig6.png"
    mod.render_figure6(cases, heatmaps, out_png)
    assert out_png.is_file() and out_png.stat().st_size > 10_000

