"""Stage-2 reporting engine, Stage-1 record extraction, and NLG evaluation.

Decomposed from the legacy ``training/train_eval_figure9_llm_variants_200.py``
god-file. All heavy optional dependencies (``bert_score``, ``pycocoevalcap``,
``matplotlib``), Stage-1 LAVIS imports (``merit_cxr.models.stage1``), and
machine-specific paths (``merit_cxr.runtime.config``) are loaded lazily so
``medgemma_direct`` and CPU unit tests import cleanly with zero Stage-1 or
private-config coupling.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from merit_cxr.cues.calibrate import load_cutpoint_file
from merit_cxr.cues.calibrate import load_thresholds as _load_class_thresholds
from merit_cxr.cues.rules import (
    ABNORMALITIES_14,
    CLASS_MAP,
    CUE_RULE_ARGMAX,
    CUE_RULE_CUTPOINTS,
    CUE_RULE_NONE,
    CUE_RULE_PAPER,
    CUE_RULES,
    DEFAULT_CUE_RULE,
    NON_ABSTAINING_CUE_RULES,
    classify_with_thresholds,
    format_findings,
    validate_cue_thresholds,
    with_cue_state,
)
from merit_cxr.data.dataset import RecordDataset
from merit_cxr.data.manifest import (
    FINDINGS_AND_IMPRESSION,
    FINDINGS_ONLY,
    split_generated_report,
)
from merit_cxr.models.reporting.capabilities import (
    MultimodalModelLoadError,
    validate_multimodal_capability,
)
from merit_cxr.models.reporting.medgemma import (
    ALL_IMAGE_MODES,
    MEDGEMMA_EXISTING_LORA,
    MEDGEMMA_MODEL_ID,
    NATIVE_PIXEL_MODES,
    PROJECT_DIR,
    SEED,
    SOFT_TOKEN_MODES,
    VICUNA_EXISTING_LORA,
    VICUNA_MODEL_ID,
    VariantLLM,
    clean_text,
    clear_memory,
    hf_kwargs,
    hf_token,
    preferred_dtype,
    set_seed,
)
from merit_cxr.models.reporting.projector import (
    SoftTokenEmbeddingWrapper,
    soft_token_bad_words_ids,
)
from merit_cxr.prompts import PromptBuilder, PromptConfig, context_from_record
from merit_cxr.prompts.paper_templates import (
    LEGACY_PROMPT_STYLES,
    NUM_IMG_TOKENS,
    PAPER_PROMPT_STYLES,
    PROMPT_STYLE_FINE,
    PROMPT_STYLE_PAPER,
    PROMPT_STYLE_PAPER_CONTEXT,
    build_instruction,
    build_native_instruction,
    build_prompt,
    image_block,
)
from merit_cxr.prompts.templates import TEMPLATE_HASH_LENGTH as _TEMPLATE_HASH_LENGTH
from merit_cxr.prompts.templates import template_hash as _prompt_template_hash
from merit_cxr.runtime.checkpoints import load_torch_checkpoint
from merit_cxr.runtime.config import load_environment_paths
from merit_cxr.schemas import Stage1Context
from merit_cxr.training.stage2.utils import (
    SCHEMA_VERSION,
    accumulation_window_size,
    adapter_is_complete,
    file_identity,
    language_lora_target_names,
    masked_label_ids,
    native_findings_instruction,
    prefix_metric_keys,
    private_bucket_violations,
    safe_prediction_row,
    section_omission_rate,
    stable_fingerprint,
)

__all__ = [
    "ABNORMALITIES_14",
    "ALL_IMAGE_MODES",
    "BERTSCORE_MODEL",
    "CLASS_MAP",
    "CUE_RULES",
    "CUE_RULE_ARGMAX",
    "CUE_RULE_CUTPOINTS",
    "CUE_RULE_NONE",
    "CUE_RULE_PAPER",
    "DEFAULT_CUE_RULE",
    "DEFAULT_RUN_NAME",
    "FINDINGS_AND_IMPRESSION",
    "FINDINGS_ONLY",
    "INSTRUCTION_TABLES",
    "LEGACY_PROMPT_STYLES",
    "MEDGEMMA_EXISTING_LORA",
    "MEDGEMMA_MODEL_ID",
    "NATIVE_PIXEL_MODES",
    "NON_ABSTAINING_CUE_RULES",
    "NUM_IMG_TOKENS",
    "PAPER_PROMPT_STYLES",
    "PROJECT_DIR",
    "PROMPT_STYLE_FINE",
    "PROMPT_STYLE_PAPER",
    "PROMPT_STYLE_PAPER_CONTEXT",
    "MultimodalModelLoadError",
    "PromptBuilder",
    "PromptConfig",
    "RecordDataset",
    "SCHEMA_VERSION",
    "SEED",
    "SOFT_TOKEN_MODES",
    "STAGE1_IMAGE_INPUT_KEYS",
    "SoftTokenEmbeddingWrapper",
    "Stage1Context",
    "VICUNA_EXISTING_LORA",
    "VICUNA_MODEL_ID",
    "VariantLLM",
    "_TEMPLATE_HASH_LENGTH",
    "_prompt_template_hash",
    "accumulation_window_size",
    "adapter_is_complete",
    "assert_private_gcs_destination",
    "build_cfg",
    "build_instruction",
    "build_native_instruction",
    "build_prompt",
    "build_stage1_model",
    "build_stage1_records",
    "classify_with_thresholds",
    "clean_text",
    "clear_memory",
    "compute_nlg",
    "compute_sectioned_nlg",
    "context_from_record",
    "data_object_identity",
    "default_stage1_config_path",
    "evaluate_variant",
    "field_value",
    "file_identity",
    "format_findings",
    "gcs_exists",
    "hf_kwargs",
    "hf_token",
    "image_block",
    "instruction_metrics",
    "language_lora_target_names",
    "load_cue_cutpoints",
    "load_thresholds",
    "load_torch_checkpoint",
    "main",
    "make_stage1_loader",
    "masked_label_ids",
    "native_findings_instruction",
    "parse_args",
    "plot_family",
    "preferred_dtype",
    "prefix_metric_keys",
    "private_bucket_violations",
    "read_gcs_csv",
    "run_cmd",
    "run_family",
    "safe_prediction_row",
    "section_omission_rate",
    "set_seed",
    "soft_token_bad_words_ids",
    "split_generated_report",
    "stable_fingerprint",
    "stage1_checkpoint_path",
    "stage1_cohort_fingerprint",
    "tokenize",
    "upload_dir",
    "upload_path",
    "validate_cue_thresholds",
    "validate_multimodal_capability",
    "with_cue_state",
]

DEFAULT_RUN_NAME = "07_all_three"
BERTSCORE_MODEL = "microsoft/deberta-xlarge-mnli"
INSTRUCTION_TABLES = {
    "vicuna": "gs://meta-cxr-checkpoint/eval/nlg_metrics_table.csv",
    "medgemma": "gs://meta-cxr-checkpoint/eval/MedGemma_QFormer/metrics/nlg_metrics_table_medgemma_qformer.csv",
}


def _env_path_or_default(attr: str, default: str = "") -> str:
    """Resolve local machine path lazily without crashing import on CI/dev hosts."""
    local_mod = sys.modules.get("local_config")
    if local_mod is not None:
        try:
            return str(getattr(local_mod, attr))
        except (AttributeError, FileNotFoundError):
            pass
    try:
        return load_environment_paths().as_legacy_globals()[attr]
    except FileNotFoundError:
        return default


def _vis_root() -> str:
    return _env_path_or_default("VIS_ROOT", "mimic-cxr")


def _split_csv_for(split: str) -> str:
    key = {
        "train": "PROCESSED_TRAIN_CSV",
        "val": "PROCESSED_VAL_CSV",
        "test": "PROCESSED_TEST_CSV",
    }[split]
    return _env_path_or_default(key, f"{split}.csv")


def run_cmd(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check, capture_output=True, text=True)


def load_cue_cutpoints(path: str | Path | None) -> dict[str, tuple[float, float]]:
    """Cutpoints for ``--cue-rule cutpoints``; refuses a test-fitted file."""
    if path is None:
        return {}
    cutpoints, metadata = load_cutpoint_file(path)
    if metadata.get("split") in (None, "test"):
        raise ValueError(
            f"{path}: cutpoints must be fitted on Stage-1 validation, got split "
            f"{metadata.get('split')!r}"
        )
    return cutpoints


def load_thresholds(path: str | Path | None) -> dict[str, dict[str, float]]:
    """Load per-class Eq. 22 thresholds, or ``{}`` for argmax."""
    if path is None:
        return {}
    return _load_class_thresholds(path)


def assert_private_gcs_destination(gcs_path: str) -> str:
    """Fail closed unless a destination bucket is demonstrably private."""
    if not gcs_path.startswith("gs://") or not gcs_path[5:].split("/", 1)[0]:
        raise ValueError("Stage-2 artifacts may only be uploaded to a private gs:// destination")
    bucket_uri = "gs://" + gcs_path[5:].split("/", 1)[0]
    describe = run_cmd(
        ["gcloud", "storage", "buckets", "describe", bucket_uri, "--format=json"],
        check=False,
    )
    policy = run_cmd(
        ["gcloud", "storage", "buckets", "get-iam-policy", bucket_uri, "--format=json"],
        check=False,
    )
    if describe.returncode != 0 or policy.returncode != 0:
        details = (describe.stderr or policy.stderr or "gcloud verification failed").strip()
        raise RuntimeError(f"cannot verify that {bucket_uri} is private; refusing upload: {details}")
    try:
        metadata = json.loads(describe.stdout or "{}")
        iam_policy = json.loads(policy.stdout or "{}")
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"cannot parse privacy metadata for {bucket_uri}; refusing upload") from exc
    violations = private_bucket_violations(metadata, iam_policy)
    if violations:
        raise RuntimeError(f"refusing upload to {bucket_uri}: {'; '.join(violations)}")
    return bucket_uri


def upload_path(path: Path, gcs_dir: str) -> None:
    run_cmd(["gcloud", "storage", "cp", str(path), gcs_dir.rstrip("/") + "/"])


def upload_dir(path: Path, gcs_dir: str) -> None:
    run_cmd(["gcloud", "storage", "cp", "-r", str(path), gcs_dir.rstrip("/") + "/"])


def gcs_exists(gcs_path: str) -> bool:
    proc = run_cmd(["gcloud", "storage", "ls", gcs_path], check=False)
    return proc.returncode == 0


def read_gcs_csv(gcs_path: str, local_dir: Path) -> pd.DataFrame:
    local = local_dir / Path(gcs_path).name
    run_cmd(["gcloud", "storage", "cp", gcs_path, str(local)])
    return pd.read_csv(local)


def _stage1():
    """Import the Stage-1 stack lazily; never imported by ``medgemma_direct``."""
    from merit_cxr.models import stage1 as lavis_loader

    return lavis_loader


def default_stage1_config_path(run_name: str) -> Path:
    return PROJECT_DIR / "pretraining/configs/encoder_comparison" / f"{run_name}.yaml"


def build_cfg(context: Stage1Context):
    return _stage1().build_cfg(context)


def stage1_checkpoint_path(context: Stage1Context, checkpoint_root: Path) -> Path:
    return context.resolve_checkpoint_path(checkpoint_root)


def build_stage1_model(context: Stage1Context, checkpoint_root: Path, device: torch.device):
    return _stage1().build_stage1_model(context, checkpoint_root, device)


def make_stage1_loader(cfg, split: str, sample_limit: int | None, num_workers: int):
    return _stage1().make_stage1_loader(cfg, split, sample_limit, num_workers)


def field_value(field: Any, index: int = 0) -> str:
    if isinstance(field, (list, tuple)):
        return str(field[index])
    try:
        return str(field[index])
    except Exception:
        return str(field)


def data_object_identity(path: str | Path) -> dict[str, Any]:
    value = str(path)
    if not value.startswith("gs://"):
        return file_identity(value)
    proc = run_cmd(
        ["gcloud", "storage", "objects", "describe", value, "--format=json"],
        check=False,
    )
    if proc.returncode == 0:
        try:
            metadata = json.loads(proc.stdout)
            return {
                "uri_hash": stable_fingerprint({"uri": value}),
                "generation": metadata.get("generation"),
                "size": metadata.get("size"),
                "md5_hash": metadata.get("md5Hash"),
                "update_time": metadata.get("updateTime"),
            }
        except (TypeError, ValueError):
            pass
    return {"uri_hash": stable_fingerprint({"uri": value}), "metadata_unavailable": True}


def stage1_cohort_fingerprint(
    context: Stage1Context,
    checkpoint_root: Path,
    split: str,
    sample_limit: int | None,
    cue_rule: str = DEFAULT_CUE_RULE,
    clean_train_images: bool = False,
    train_seed: int = SEED,
) -> tuple[str, dict[str, Any]]:
    ckpt_path = stage1_checkpoint_path(context, checkpoint_root)
    cfg_path = context.resolve_config_path(default_stage1_config_path(context.run_name))
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_name": context.run_name,
        "split": split,
        "sample_limit": sample_limit if sample_limit and sample_limit > 0 else "all",
        "checkpoint": file_identity(ckpt_path),
        "stage1_config": file_identity(cfg_path),
        "split_csv": data_object_identity(_split_csv_for(split)),
        "thresholds": stable_fingerprint(context.fingerprint_payload()["thresholds"], length=32),
        "vis_root_name": Path(_vis_root()).name,
    }
    if context.cutpoints:
        payload["cutpoints"] = stable_fingerprint(
            context.fingerprint_payload()["cutpoints"], length=32
        )
    payload["cue_rule"] = cue_rule
    if clean_train_images and split == "train":
        payload["train_images"] = "clean"
    elif split == "train" and train_seed != SEED:
        payload["train_seed"] = int(train_seed)
    if getattr(context, "config_options", ()):
        payload["stage1_options"] = list(context.config_options)
    return stable_fingerprint(payload), payload


#: Batch keys ``build_stage1_records`` hands to ``Blip2Qformer.forward_image``.
#: The four own-preprocessing inputs (MedCLIP Swin, native PubMedCLIP, D-020 /
#: D-022) were missing until 2026-10-06, so a Stage-1 checkpoint trained with
#: ``model.pubmedclip.preprocess: native`` failed on the first study with
#: "needs the dataset's pubmedclip_image" -- the dataset emitted them and this
#: filter dropped them. Pinned by ``tests/test_stage1_record_inputs.py``.
STAGE1_IMAGE_INPUT_KEYS = frozenset({
    "image",
    "aux_image",
    "aux_mask",
    "anchor_view_id",
    "aux_view_ids",
    "swin_image",
    "aux_swin_image",
    "pubmedclip_image",
    "aux_pubmedclip_image",
    "biovil_feat",
    "pubmedclip_feat",
    "swin_feat",
    "raddino_feat",
    "aux_biovil_feat",
    "aux_pubmedclip_feat",
    "aux_swin_feat",
    "aux_raddino_feat",
})


@torch.no_grad()
def build_stage1_records(
    context: Stage1Context,
    checkpoint_root: Path,
    output_dir: Path,
    split: str,
    sample_limit: int | None,
    num_workers: int,
    cue_rule: str = DEFAULT_CUE_RULE,
    clean_train_images: bool = False,
    train_seed: int = SEED,
) -> list[dict]:
    """Build Q-Former records. Stage-1 only -- native MedGemma must not call this.

    ``medgemma_direct`` records come from ``training/dataio/manifest.py`` via
    ``run_medgemma_qlora.build_native_records``, which reads the split CSVs
    directly. This function loads a Stage-1 checkpoint and iterates
    ``MIMIC_CXR_Dataset``, so routing native mode through it would reintroduce
    exactly the Stage-1 coupling the pipeline split exists to remove.
    """
    validate_cue_thresholds(context, cue_rule)
    cohort_id, cohort = stage1_cohort_fingerprint(
        context, checkpoint_root, split, sample_limit, cue_rule,
        clean_train_images, train_seed,
    )
    limit_name = str(sample_limit) if sample_limit and sample_limit > 0 else "all"
    # This local-only cache necessarily contains target report text and image
    # paths. Upload functions intentionally never include this directory.
    cache_dir = output_dir / ".sensitive_stage1_cache"
    cache_path = cache_dir / f"{context.run_name}_{split}_qformer_{limit_name}_{cohort_id}.pt"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        print(f"[stage1] reusing {cache_path}")
        cached = load_torch_checkpoint(cache_path)
        if cached.get("cohort_id") == cohort_id:
            return [with_cue_state(record, cue_rule) for record in cached["records"]]
        print("[stage1] cache manifest mismatch; rebuilding")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg, model = build_stage1_model(context, checkpoint_root, device)
    if clean_train_images:
        # Soft tokens and cues of train records from the same clean image
        # pipeline as val/test (no random affine / jitter).
        cfg.datasets_cfg.mimic_cxr.vis_processor.train.augmentation.enabled = False
    loader = make_stage1_loader(cfg, split, sample_limit, num_workers)
    if clean_train_images and getattr(loader.dataset, "augmentation_enabled", False):
        raise RuntimeError("clean_train_images was requested but augmentation is still on")
    records = []
    skipped_invalid_targets = 0
    image_input_keys = STAGE1_IMAGE_INPUT_KEYS
    for batch in tqdm(loader, desc=f"stage1 {split}"):
        generation_mask = batch.get("generation_mask")
        if not torch.is_tensor(generation_mask) or generation_mask.numel() != 1:
            raise RuntimeError("Stage-2 requires one scalar generation_mask per Stage-1 batch")
        if not bool(generation_mask.reshape(-1)[0].item()):
            skipped_invalid_targets += 1
            continue
        target = field_value(batch["text_output"]).strip()
        if not target:
            raise RuntimeError("generation_mask=true but FINDINGS target is blank")

        record = {
            "index": len(records),
            "sample_key": stable_fingerprint(
                {"cohort": cohort_id, "dicom": field_value(batch.get("dicom_id", ""))},
                length=24,
            ),
            "ref": target,
            "image_path": field_value(batch.get("image_path", "")),
        }
        model_inputs = {
            key: value.to(device, non_blocking=True)
            for key, value in batch.items()
            if key in image_input_keys and torch.is_tensor(value)
        }
        logits, qformer = model.forward_image(model_inputs)
        # Stored raw and always, so the R1 cue override (training/dataio/cue_override.py)
        # and any later analysis can read `q` without a second encode pass. 42 floats.
        record["class_logits"] = logits[0].detach().cpu().float()
        record["pred_groups"] = classify_with_thresholds(
            context,
            logits[0].detach().cpu(),
            cue_rule=cue_rule,
        )
        record["qformer_embs"] = qformer[0].detach().cpu().to(torch.float16)
        records.append(with_cue_state(record, cue_rule))
    tmp_path = cache_path.with_suffix(".tmp")
    torch.save(
        {
            "schema_version": SCHEMA_VERSION,
            "cohort_id": cohort_id,
            "cohort": cohort,
            "contains_sensitive_data": True,
            "records": records,
        },
        tmp_path,
    )
    tmp_path.replace(cache_path)
    print(
        f"[stage1] wrote {cache_path} ({len(records)} valid FINDINGS records; "
        f"skipped {skipped_invalid_targets} invalid targets)"
    )
    del model
    clear_memory()
    return records


def tokenize(text: str):
    return re.findall(r"\w+", str(text).lower())


def compute_nlg(preds: list[str], refs: list[str]) -> dict:
    import nltk
    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
    from nltk.translate.meteor_score import meteor_score

    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet", quiet=True)
    smooth = SmoothingFunction().method1
    meteor_vals = []
    tokenized_predictions = [tokenize(pred) for pred in preds]
    tokenized_references = [[tokenize(ref)] for ref in refs]
    for pred, ref in zip(preds, refs, strict=False):
        pred_tok = tokenize(pred)
        ref_tok = [tokenize(ref)]
        if not pred_tok:
            meteor_vals.append(0.0)
            continue
        try:
            meteor_vals.append(meteor_score(ref_tok, pred_tok) if ref_tok and isinstance(ref_tok[0], list) else meteor_score(ref_tok, pred_tok))
        except Exception:
            try:
                meteor_vals.append(meteor_score([tokenize(ref)], pred_tok))
            except Exception:
                meteor_vals.append(0.0)
    gts = {i: [r] for i, r in enumerate(refs)}
    res = {i: [p] for i, p in enumerate(preds)}
    try:
        from pycocoevalcap.rouge.rouge import Rouge
        _, rouge_scores = Rouge().compute_score(gts, res)
        rouge_l = float(np.mean(rouge_scores))
    except Exception:
        rouge_l = 0.0
    try:
        from pycocoevalcap.cider.cider import Cider
        cider, _ = Cider().compute_score(gts, res)
        cider = float(cider) if cider else 0.0
    except Exception:
        cider = 0.0
    from bert_score import score as bert_score_fn
    _p, _r, f1 = bert_score_fn(
        preds,
        refs,
        lang="en",
        model_type=BERTSCORE_MODEL,
        rescale_with_baseline=False,
        verbose=False,
        device="cpu",
    )
    bleu = {}
    for n in range(1, 5):
        weights = tuple(1.0 / n if i < n else 0.0 for i in range(4))
        bleu[n] = corpus_bleu(
            tokenized_references,
            tokenized_predictions,
            weights=weights,
            smoothing_function=smooth,
        )
    return {
        "BLEU-1": round(float(bleu[1]), 4),
        "BLEU-2": round(float(bleu[2]), 4),
        "BLEU-3": round(float(bleu[3]), 4),
        "BLEU-4": round(float(bleu[4]), 4),
        "METEOR": round(float(np.mean(meteor_vals)), 4),
        "ROUGE-L": round(rouge_l, 4),
        "CIDEr": round(cider, 4),
        "BERTScore": round(float(f1.mean().item()), 4),
    }


def _unzip_sections(texts: list[str]) -> tuple[list[str], list[str]]:
    """Split each text into (findings, impression), keeping row alignment."""
    findings: list[str] = []
    impression: list[str] = []
    for text in texts:
        section_findings, section_impression = split_generated_report(text)
        findings.append(section_findings)
        impression.append(section_impression)
    return findings, impression


def compute_sectioned_nlg(preds: list[str], refs: list[str], section_mode: str) -> dict:
    """Score the full report and, when both sections are targets, each section.

    ``split_generated_report`` treats an unheadered generation as FINDINGS with an
    empty IMPRESSION rather than duplicating it into both, so a model that never
    emits an IMPRESSION header scores 0 on the impression block instead of being
    silently credited with its findings text.
    """
    metrics = compute_nlg(preds, refs)
    if section_mode != FINDINGS_AND_IMPRESSION:
        return metrics

    pred_findings, pred_impression = _unzip_sections(preds)
    ref_findings, ref_impression = _unzip_sections(refs)
    for label, pred_section, ref_section in (
        ("Findings", pred_findings, ref_findings),
        ("Impression", pred_impression, ref_impression),
    ):
        metrics.update(
            prefix_metric_keys(
                compute_nlg(list(pred_section), list(ref_section)), label
            )
        )
    metrics["FindingsOmissionRate"] = round(
        section_omission_rate(list(pred_findings), list(ref_findings)), 6
    )
    metrics["ImpressionOmissionRate"] = round(
        section_omission_rate(list(pred_impression), list(ref_impression)), 6
    )
    return metrics


def evaluate_variant(
    family: str,
    variant: str,
    llm: VariantLLM,
    records: list[dict],
    out_dir: Path,
    max_new_tokens: int,
    prompt_style: str,
    *,
    cohort_id: str | None = None,
    include_sensitive_fields: bool = False,
    section_mode: str = FINDINGS_ONLY,
    context: Stage1Context,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cohort_id = cohort_id or stable_fingerprint(
        {
            "sample_keys": [record.get("sample_key", record.get("index")) for record in records],
            "count": len(records),
        }
    )
    adapter_path = Path(llm.adapter) if llm.adapter else None
    adapter_manifest = file_identity(adapter_path / "manifest.json") if adapter_path else {"base": True}
    eos_token_id = getattr(getattr(llm.model, "generation_config", None), "eos_token_id", None)
    if eos_token_id is None:
        eos_token_id = llm.tokenizer.eos_token_id
    eval_id = stable_fingerprint(
        {
            "schema_version": SCHEMA_VERSION,
            "family": family,
            "variant": variant,
            "run": context.run_name,
            "image_mode": llm.image_mode,
            "cohort_id": cohort_id,
            "adapter": adapter_manifest,
            "max_new_tokens": max_new_tokens,
            "prompt_style": prompt_style,
            "prompt": llm._prompt_metadata(),
            "eos_token_id": eos_token_id,
            "section_mode": section_mode,
        }
    )
    stem = f"{family}_{variant}_{llm.image_mode}_{context.run_name}_{eval_id}"
    # Generated text is a MIMIC derivative. Keep it in an explicitly sensitive
    # local resume cache; upload callers only copy aggregate files in out_dir.
    prediction_cache = out_dir / ".sensitive_predictions"
    prediction_cache.mkdir(parents=True, exist_ok=True)
    jsonl_path = prediction_cache / f"predictions_{stem}.jsonl"
    metrics_path = out_dir / f"metrics_{stem}.json"
    if metrics_path.exists() and jsonl_path.exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    preds: list[str] = []
    failures = 0
    if jsonl_path.exists():
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                preds.append(str(item.get("pred", "")))
                failures += int(not bool(item.get("generation_ok", True)))
        if len(preds) > len(records):
            preds, failures = [], 0
        elif preds:
            print(f"[{family} {variant}] resuming eval from {len(preds)}/{len(records)} records")
    refs = [str(record["ref"]) for record in records]
    mode = "a" if preds else "w"
    with open(jsonl_path, mode, encoding="utf-8") as f:
        for record in tqdm(records[len(preds) :], desc=f"{family} {variant} eval"):
            generation_ok = True
            try:
                pred = llm.generate(record, prompt_style, max_new_tokens)
            except Exception as exc:
                print(f"generate failed at {record.get('index')}: {exc}")
                pred = ""
                generation_ok = False
                failures += 1
            preds.append(pred)
            row = safe_prediction_row(
                sample_key=record.get("sample_key", stable_fingerprint({"index": record.get("index")})),
                index=record.get("index", len(preds) - 1),
                prediction=pred,
                generation_ok=generation_ok,
            )
            if include_sensitive_fields:
                row.update({"ref": str(record["ref"]), "image_path": str(record.get("image_path", ""))})
            f.write(json.dumps(row) + "\n")
            f.flush()
    metrics = compute_sectioned_nlg(preds, refs, section_mode)
    metrics.update(
        {
            "Family": family,
            "SectionMode": section_mode,
            "Variant": variant,
            "Run": context.run_name,
            "ImageMode": llm.image_mode,
            "N": len(records),
            "MaxNewTokens": max_new_tokens,
            "CohortId": cohort_id,
            "EvalId": eval_id,
            "GenerationFailures": failures,
            "GenerationFailureRate": round(failures / max(len(records), 1), 6),
            "PredictionsFile": jsonl_path.name,
        }
    )
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def instruction_metrics(context: Stage1Context, family: str, work_dir: Path) -> dict:
    table = read_gcs_csv(INSTRUCTION_TABLES[family], work_dir)
    row = table[table["Run"] == context.run_name].iloc[0]
    return {
        "Family": family,
        "Variant": "instruction",
        "Run": context.run_name,
        "N": 200,
        "BLEU-1": float(row["BLEU-1"]),
        "BLEU-2": float(row["BLEU-2"]),
        "BLEU-3": float(row["BLEU-3"]),
        "BLEU-4": float(row["BLEU-4"]),
        "METEOR": float(row["METEOR"]),
        "ROUGE-L": float(row["ROUGE-L"]),
        "CIDEr": float(row["CIDEr"]),
        "BERTScore": float(row["BERTScore"]),
        "Source": INSTRUCTION_TABLES[family],
    }


def plot_family(family: str, metrics_df: pd.DataFrame, out_dir: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["BERTScore", "BLEU-4", "ROUGE-L", "METEOR", "CIDEr"]
    names = {
        "base": "Base LLM",
        "fine": "Fine-Tuned LLM",
        "instruction": "Instruction-Tuned LLM",
    }
    colors = {"base": "#2563eb", "fine": "#16a34a", "instruction": "#dc2626"}
    linestyles = {"base": "--", "fine": "-", "instruction": "-."}
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]
    fig = plt.figure(figsize=(6.8, 6.4), dpi=220)
    ax = fig.add_subplot(111, polar=True)
    for variant in ["base", "fine", "instruction"]:
        row = metrics_df[metrics_df["Variant"] == variant].iloc[0]
        values = [float(row[m]) for m in labels]
        values += values[:1]
        ax.plot(angles, values, label=names[variant], color=colors[variant], linestyle=linestyles[variant], linewidth=2.0)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10)
    max_value = max(float(metrics_df[m].max()) for m in labels)
    rmax = max(0.5, min(1.0, np.ceil((max_value + 0.06) * 10) / 10))
    ax.set_ylim(0, rmax)
    yticks = np.arange(0.1, rmax + 0.001, 0.1)
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{x:.1f}" for x in yticks], fontsize=8, color="#555555")
    ax.grid(color="#b8b8b8", linewidth=0.65, alpha=0.85)
    title_name = "Vicuna" if family == "vicuna" else "MedGemma1.5"
    ax.set_title(f"{title_name} LLM Comparison", fontsize=12, pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.12), fontsize=8, frameon=True)
    fig.text(0.08, 0.035, "Figure 9. Effect of Tuned LLMs.", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0.03, 0.07, 0.96, 0.96))
    png = out_dir / f"figure9_{family}_three_llm_types_200.png"
    pdf = out_dir / f"figure9_{family}_three_llm_types_200.pdf"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return {"figure_png": str(png), "figure_pdf": str(pdf)}


def run_family(context: Stage1Context, args: argparse.Namespace, family: str, train_records: list[dict], test_records: list[dict], root: Path) -> dict:
    family_dir = root / family
    adapters_dir = family_dir / "adapters"
    eval_dir = family_dir / "eval"
    family_dir.mkdir(parents=True, exist_ok=True)
    fine_adapter_dir = adapters_dir / f"{family}_fine_lora_200"

    metrics = []

    if (not args.skip_existing_eval) or not (eval_dir / f"metrics_{family}_base_{context.run_name}.json").exists():
        print(f"[{family}] evaluating base")
        llm = VariantLLM(family)
        metrics.append(evaluate_variant(family, "base", llm, test_records, eval_dir, args.max_new_tokens, "fine", context=context))
        del llm
        clear_memory()
    else:
        metrics.append(json.loads((eval_dir / f"metrics_{family}_base_{context.run_name}.json").read_text(encoding="utf-8")))

    if not args.skip_train and (args.force or not adapter_is_complete(fine_adapter_dir, "qformer")):
        print(f"[{family}] training fine LoRA -> {fine_adapter_dir}")
        llm = VariantLLM(family, train_adapter=True)
        llm.train_fine(train_records, fine_adapter_dir, args.train_epochs, args.train_lr, args.grad_accum)
        del llm
        clear_memory()

    if args.skip_train and not adapter_is_complete(fine_adapter_dir, "qformer"):
        raise RuntimeError(
            f"--skip-train requested but adapter is incomplete: {fine_adapter_dir}"
        )

    print(f"[{family}] evaluating fine")
    usable_adapter = fine_adapter_dir if adapter_is_complete(fine_adapter_dir, "qformer") else None
    llm = VariantLLM(family, adapter=usable_adapter)
    llm.load_img_proj_if_present(fine_adapter_dir)
    metrics.append(evaluate_variant(family, "fine", llm, test_records, eval_dir, args.max_new_tokens, "fine", context=context))
    del llm
    clear_memory()

    metrics.append(instruction_metrics(context, family, family_dir))

    df = pd.DataFrame(metrics)
    csv_path = family_dir / f"figure9_{family}_three_llm_types_200_metrics.csv"
    json_path = family_dir / f"figure9_{family}_three_llm_types_200_metrics.json"
    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    plot_outputs = plot_family(family, df, family_dir)

    summary = {
        "family": family,
        "sample_limit": args.sample_limit,
        "train_samples": len(train_records),
        "test_samples": len(test_records),
        "fine_adapter": str(fine_adapter_dir),
        "metrics_csv": str(csv_path),
        "metrics_json": str(json_path),
        **plot_outputs,
    }
    summary_path = family_dir / f"figure9_{family}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.gcs_output and not args.no_upload:
        safe_outputs = [csv_path, json_path, summary_path]
        safe_outputs.extend(Path(path) for path in plot_outputs.values())
        safe_outputs.extend(eval_dir.glob("metrics_*.json"))
        for path in safe_outputs:
            upload_path(path, f"{args.gcs_output}/{family}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["vicuna", "medgemma"], choices=["vicuna", "medgemma"])
    parser.add_argument("--checkpoint-root", default="checkpoints")
    parser.add_argument("--output-dir", default="output/figure9_llm_variants_200")
    parser.add_argument("--gcs-output", help="Opt-in private gs:// output prefix")
    parser.add_argument("--train-limit", type=int, default=200)
    parser.add_argument("--val-limit", type=int, default=50)
    parser.add_argument("--test-limit", type=int, default=200)
    parser.add_argument("--train-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--img-proj-lr", type=float, default=1e-3)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--image-mode", choices=sorted(ALL_IMAGE_MODES), default="qformer")
    parser.add_argument("--no-upload", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(SEED)
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    checkpoint_root = Path(args.checkpoint_root)
    context = Stage1Context(
        run_name=DEFAULT_RUN_NAME,
        thresholds=load_thresholds(getattr(args, "threshold_path", None)),
    )

    train_records = build_stage1_records(context, checkpoint_root, root, "train", args.sample_limit, args.num_workers)
    test_records = build_stage1_records(context, checkpoint_root, root, "test", args.sample_limit, args.num_workers)

    summaries = {}
    for family in args.models:
        summaries[family] = run_family(context, args, family, train_records, test_records, root)

    summary_path = root / "figure9_llm_variants_200_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    if args.gcs_output and not args.no_upload:
        upload_path(summary_path, args.gcs_output)
        upload_path(Path(__file__), f"{args.gcs_output}/scripts")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
