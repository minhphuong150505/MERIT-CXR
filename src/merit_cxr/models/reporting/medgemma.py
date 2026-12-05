"""MedGemma 1.5 4B (4-bit NF4 + QLoRA) reporting model wrapper.

Decomposed from the legacy 2,195-line ``train_eval_figure9_llm_variants_200.py``
script so model definition is cleanly separated from Stage-1 record extraction,
prompt templates, NLG evaluation, and training orchestration.

Zero eager imports of ``bert_score``, ``pycocoevalcap``, ``matplotlib``,
``local_config``, or Stage-1 LAVIS modules.
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("DISABLE_TORCH_COMPILE", "1")

import numpy as np
import torch
import torch.nn as nn
import transformers
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)

from merit_cxr.data.dataset import RecordDataset
from merit_cxr.models.reporting.capabilities import (
    MultimodalModelLoadError,
    validate_multimodal_capability,
)
from merit_cxr.models.reporting.projector import (
    SoftTokenEmbeddingWrapper,
    soft_token_bad_words_ids,
)
from merit_cxr.prompts import PromptBuilder, PromptConfig, context_from_record
from merit_cxr.prompts.paper_templates import (
    LEGACY_PROMPT_STYLES,
    NUM_IMG_TOKENS,
    PROMPT_STYLE_FINE,
    PROMPT_STYLE_PAPER_CONTEXT,
    build_native_instruction,
    build_prompt,
)
from merit_cxr.prompts.templates import TEMPLATE_HASH_LENGTH as _TEMPLATE_HASH_LENGTH
from merit_cxr.prompts.templates import template_hash as _prompt_template_hash
from merit_cxr.runtime.checkpoints import load_torch_checkpoint
from merit_cxr.runtime.config import find_repo_root
from merit_cxr.training.stage2.utils import (
    SCHEMA_VERSION,
    accumulation_window_size,
    adapter_is_complete,
    language_lora_target_names,
    masked_label_ids,
)

PROJECT_DIR = find_repo_root()
SEED = 16
VICUNA_MODEL_ID = "lmsys/vicuna-7b-v1.3"
MEDGEMMA_MODEL_ID = "google/medgemma-1.5-4b-it"
VICUNA_EXISTING_LORA = PROJECT_DIR / "checkpoints/lora-vicuna-7b-report-20250621"
MEDGEMMA_EXISTING_LORA = "DeepRadiology/medgemma1.5-CXR"

NATIVE_PIXEL_MODES = frozenset({"native", "native_qformer"})
SOFT_TOKEN_MODES = frozenset({"qformer", "native_qformer"})
ALL_IMAGE_MODES = frozenset({"qformer", "native", "native_qformer", "text_only"})


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clear_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def hf_token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")


def hf_kwargs() -> dict[str, Any]:
    token = hf_token()
    return {"token": token} if token else {}


def preferred_dtype() -> torch.dtype:
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def clean_text(text: str) -> str:
    text = str(text).strip()
    for marker in ["ASSISTANT:", "Assistant:", "assistant:", "model:", "model\n"]:
        if marker in text:
            text = text.split(marker)[-1].strip()
    return text


class VariantLLM:
    #: Which legacy string prompt this instance trains and generates with. The
    #: class default keeps partial ``object.__new__`` instances on ``fine``.
    legacy_prompt_style: str = PROMPT_STYLE_FINE

    def __init__(
        self,
        family: str,
        adapter: str | Path | None = None,
        train_adapter: bool = False,
        quantize_4bit: bool = False,
        image_mode: str = "qformer",
        lora_rank: int = 8,
        lora_alpha: int = 16,
        gradient_checkpointing: bool = True,
        prompt_config: PromptConfig | None = None,
        legacy_prompt_style: str = PROMPT_STYLE_FINE,
    ):
        if image_mode not in ALL_IMAGE_MODES:
            raise ValueError(f"image_mode must be one of {sorted(ALL_IMAGE_MODES)}")
        if image_mode in {"native", "native_qformer", "text_only"} and family != "medgemma":
            raise ValueError(f"{image_mode} image mode is only supported for MedGemma")
        if image_mode == "native_qformer" and prompt_config is None:
            # The soft tokens live in the prompt text, and the legacy
            # build_native_instruction() emits none. Without a v2 prompt config
            # the substitution would find zero positions and silently return the
            # embeddings untouched -- a run that looks exactly like a working
            # combined mode while being plain native MedGemma.
            raise ValueError(
                "native_qformer requires --prompt-config: the soft-token "
                "placeholders come from the v2 prompt builder, and the legacy "
                "instruction emits none"
            )
        # Opt-in v2 prompt builder. None keeps the exact legacy prompt strings.
        if prompt_config is not None:
            if family != "medgemma":
                raise ValueError("prompt_config is only supported for MedGemma")
            if prompt_config.visual_mode.image_mode != image_mode:
                raise ValueError(
                    f"prompt_config.visual_mode={prompt_config.visual_mode.value} "
                    f"maps to image_mode {prompt_config.visual_mode.image_mode!r}, "
                    f"which does not match image_mode={image_mode!r}"
                )
        self.prompt_config = prompt_config
        if legacy_prompt_style not in LEGACY_PROMPT_STYLES:
            raise ValueError(
                f"legacy_prompt_style must be one of {LEGACY_PROMPT_STYLES}, "
                f"got {legacy_prompt_style!r}"
            )
        if legacy_prompt_style != PROMPT_STYLE_FINE and prompt_config is not None:
            raise ValueError("legacy_prompt_style applies only when prompt_config is None")
        self.legacy_prompt_style = legacy_prompt_style
        # ``text_only`` is reachable only via the explicitly-named
        # text_only_language_prior_ablation pipeline mode. It is never a
        # fallback and never a default.
        self.capability = None
        self.family = family
        self.adapter = adapter
        self.train_adapter = train_adapter
        self.image_mode = image_mode
        self.quantize_4bit = quantize_4bit and family != "vicuna"
        self.dtype = preferred_dtype()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = None
        self.img_token = "<IMG>" if family == "vicuna" else "<qformer_soft_token>"

        if family == "vicuna":
            self.model_id = VICUNA_MODEL_ID
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_id,
                use_fast=False,
                truncation_side="right",
                padding_side="right",
                **hf_kwargs(),
            )
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.unk_token or self.tokenizer.eos_token
            self.tokenizer.add_special_tokens({"additional_special_tokens": [self.img_token]})
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
                **hf_kwargs(),
            )
            self.model.resize_token_embeddings(len(self.tokenizer))
        else:
            self.model_id = MEDGEMMA_MODEL_ID
            self.processor = AutoProcessor.from_pretrained(self.model_id, **hf_kwargs())
            self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
            self.tokenizer.truncation_side = "right"
            self.tokenizer.padding_side = "right"
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            load_kwargs = dict(
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
                attn_implementation="eager",
                **hf_kwargs(),
            )
            if self.quantize_4bit:
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=self.dtype,
                    bnb_4bit_use_double_quant=True,
                )
                # Single-process, single-GPU by design.
                # Pin to the current CUDA device rather than literal 0 so
                # CUDA_VISIBLE_DEVICES selection is honoured. Multi-GPU would
                # need DDP, not a wider device_map.
                load_kwargs["device_map"] = {
                    "": torch.cuda.current_device() if torch.cuda.is_available() else "cpu"
                }
            # NO SILENT FALLBACK. This used to be a try/except that dropped to
            # AutoModelForCausalLM on any failure, which turned a vision run
            # into a language-prior run under a vision run's name. See
            # training/medgemma/capabilities.py for why that invalidates the
            # ablation rather than merely degrading it.
            if self.image_mode == "text_only":
                # Reached only when the user explicitly selected
                # text_only_language_prior_ablation.
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_id, **load_kwargs
                )
            else:
                try:
                    self.model = AutoModelForImageTextToText.from_pretrained(
                        self.model_id, **load_kwargs
                    )
                except Exception as exc:
                    raise MultimodalModelLoadError(
                        model_id=self.model_id,
                        revision=load_kwargs.get("revision"),
                        transformers_version=getattr(transformers, "__version__", None),
                        original=exc,
                    ) from exc
                self.capability = validate_multimodal_capability(
                    self.model,
                    self.processor,
                    model_id=self.model_id,
                    revision=load_kwargs.get("revision"),
                    transformers_version=getattr(transformers, "__version__", None),
                )
            new_specials = []
            if self.image_mode in SOFT_TOKEN_MODES and self.img_token not in self.tokenizer.get_vocab():
                new_specials.append(self.img_token)
            if new_specials:
                self.tokenizer.add_special_tokens({"additional_special_tokens": new_specials})
                self.model.resize_token_embeddings(len(self.tokenizer))
            if self.quantize_4bit:
                self.model = prepare_model_for_kbit_training(
                    self.model, use_gradient_checkpointing=gradient_checkpointing and train_adapter
                )
                self._align_output_head_dtype()

        if not self.quantize_4bit:
            self.model.to(self.device)
        self.img_token_id = None
        self.img_proj = None
        if self.image_mode in SOFT_TOKEN_MODES:
            self.img_token_id = self.tokenizer.convert_tokens_to_ids(self.img_token)
            if self.img_token_id is None or self.img_token_id < 0:
                raise RuntimeError(f"could not register image token {self.img_token}")
            hidden = int(self.model.get_input_embeddings().weight.shape[-1])
            # Keep the newly initialized bridge in fp32; it is much smaller than
            # the LLM and benefits from stable updates at its higher learning rate.
            self.img_proj = nn.Linear(768, hidden).to(self.device, dtype=torch.float32)
        if adapter:
            self.model = PeftModel.from_pretrained(self.model, str(adapter), is_trainable=train_adapter)
        elif train_adapter:
            targets = self._language_lora_targets()
            cfg = LoraConfig(
                r=lora_rank,
                lora_alpha=lora_alpha,
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=targets,
            )
            self.model = get_peft_model(self.model, cfg)

        if hasattr(self.model, "config"):
            self.model.config.use_cache = False
        if getattr(self.model, "generation_config", None) is not None:
            self.model.generation_config.pad_token_id = self.tokenizer.pad_token_id
            # Chat models may stop at both EOS and end-of-turn. Replacing this
            # list with tokenizer EOS discards the terminator used by targets.
            if self.model.generation_config.eos_token_id is None:
                self.model.generation_config.eos_token_id = self.tokenizer.eos_token_id

        if not self.quantize_4bit:
            self.model.to(self.device)
        else:
            self._align_output_head_dtype()

    def _language_lora_targets(self) -> list[str]:
        suffixes = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
        if self.family == "vicuna":
            return sorted(suffixes)
        # QLoRA replaces ``nn.Linear`` with bitsandbytes Linear4bit modules,
        # so selecting by module type yields an empty target list.  Restrict by
        # full module name instead, while retaining the guard against adapting
        # MedGemma's vision tower.
        names = language_lora_target_names(
            [name for name, _module in self.model.named_modules()]
        )
        if not names:
            raise RuntimeError(
                "could not identify MedGemma language-layer LoRA targets; refusing to "
                "fall back to all-linear because that also adapts the vision tower"
            )
        return names

    def _align_output_head_dtype(self) -> None:
        candidates = [
            self.model,
            getattr(self.model, "base_model", None),
            getattr(getattr(self.model, "base_model", None), "model", None),
        ]
        for module in candidates:
            head = getattr(module, "lm_head", None)
            if head is not None:
                head.to(device=self.device, dtype=self.dtype)

    def parameter_report(self) -> dict:
        """Trainable/frozen accounting for the run manifest.

        Under NF4 the base weights are packed, so ``total`` is the storage
        element count rather than the dense parameter count. The trainable and
        LoRA figures are exact because adapters are never quantized.
        """
        vision_markers = ("vision_tower", "vision_model", "image_tower", "multi_modal_projector")
        total = trainable = lora = vision = trainable_vision = 0
        for name, param in self.model.named_parameters():
            count = param.numel()
            is_vision = any(marker in name for marker in vision_markers)
            total += count
            vision += count if is_vision else 0
            if param.requires_grad:
                trainable += count
                lora += count if "lora_" in name else 0
                trainable_vision += count if is_vision else 0
        projector = (
            sum(p.numel() for p in self.img_proj.parameters())
            if self.img_proj is not None
            else 0
        )
        return {
            "total_parameters": total + projector,
            "trainable_parameters": trainable + projector,
            "lora_parameters": lora,
            "projector_parameters": projector,
            "vision_parameters": vision,
            "trainable_vision_parameters": trainable_vision,
            "trainable_fraction": round(
                (trainable + projector) / max(total + projector, 1), 6
            ),
            "note": "NF4-packed base weights; trainable/LoRA counts are exact",
        }

    def assert_vision_tower_frozen(self) -> None:
        """LoRA must adapt language layers only unless explicitly configured.

        ``target_modules="all-linear"`` would also wrap the image tower, which
        silently changes what the ablation is measuring.
        """
        report = self.parameter_report()
        if report["trainable_vision_parameters"]:
            raise RuntimeError(
                "LoRA targets reached MedGemma's vision tower "
                f"({report['trainable_vision_parameters']} trainable vision params); "
                "language-only targeting is required"
            )

    def _prompt_metadata(self) -> dict:
        """Reproducibility record for the prompt used by this run."""
        if self.prompt_config is None:
            if self.legacy_prompt_style == PROMPT_STYLE_FINE:
                # Byte-identical to what every earlier run recorded, so their
                # evaluation-cache identities still match.
                return {
                    "builder": "legacy",
                    "version": "legacy_build_instruction",
                    "image_mode": self.image_mode,
                    "num_img_tokens": NUM_IMG_TOKENS,
                }
            metadata = {
                "builder": "legacy",
                "version": "paper_build_instruction",
                "prompt_style": self.legacy_prompt_style,
                "image_mode": self.image_mode,
                "num_img_tokens": NUM_IMG_TOKENS,
            }
            if self.legacy_prompt_style == PROMPT_STYLE_PAPER_CONTEXT:
                # Only here, so the `paper` metadata stays byte-identical.
                try:
                    from training.dataio.study_context import (
                        MAX_INDICATION_WORDS,
                        MAX_PRIOR_WORDS,
                    )
                except ImportError:  # script layout
                    from dataio.study_context import MAX_INDICATION_WORDS, MAX_PRIOR_WORDS

                metadata["context"] = {
                    "fields": ["indication", "prior_findings", "prior_days"],
                    "max_indication_words": MAX_INDICATION_WORDS,
                    "max_prior_words": MAX_PRIOR_WORDS,
                }
            return metadata
        config = self.prompt_config
        return {
            "builder": "stage2.prompts.PromptBuilder",
            "version": config.version,
            "visual_mode": config.visual_mode.value,
            "normal_policy": config.normal_policy.value,
            "negative_policy": config.negative_policy.value,
            "uncertainty_policy": config.uncertainty_policy.value,
            "temporal_target_policy": config.temporal_target_policy.value,
            "config_hash": config.config_hash(),
            # Positional, so a test that stubs this with ``lambda *args`` still
            # works. The middle argument is the digest length's own default.
            "template_hash": _prompt_template_hash(config.visual_mode, _TEMPLATE_HASH_LENGTH),
            "num_img_tokens": NUM_IMG_TOKENS,
            # The learnable finding-token branch was removed 2026-11-27. These two
            # constants are what every adapter and evaluation cache recorded with it
            # off, so they stay: dropping them would change those identities.
            "finding_tokens": "off",
            "num_finding_tokens": 0,
            "tokenizer": self.model_id,
            "processor": self.model_id,
        }

    def save_adapter(
        self,
        out_dir: Path,
        *,
        status: str = "complete",
        trainer_state: dict | None = None,
        training_config: dict | None = None,
    ) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(out_dir)
        if self.img_proj is not None:
            torch.save(self.img_proj.state_dict(), out_dir / "img_proj.pt")
        prompt_meta = self._prompt_metadata()
        meta = {
            "family": self.family,
            "model_id": self.model_id,
            "img_token": self.img_token,
            "img_token_id": self.img_token_id,
            "num_img_tokens": NUM_IMG_TOKENS,
            "image_mode": self.image_mode,
            # Kept constant after the finding-token branch was removed (2026-11-27).
            "finding_tokens": "off",
            "finding_token": None,
            "finding_token_id": None,
            "prompt": prompt_meta,
            # Recorded so a checkpoint can never be mistaken later for a vision
            # run when it was in fact the language-prior ablation.
            **(
                self.capability.as_metadata()
                if self.capability is not None
                else {"multimodal": False, "capability_checks": {}, "capability_failures": []}
            ),
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "status": status,
            "family": self.family,
            "model_id": self.model_id,
            "image_mode": self.image_mode,
            "prompt": prompt_meta,
            "training_config": training_config or {},
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if trainer_state is not None:
            torch.save(trainer_state, out_dir / "trainer_state.pt")

    def load_img_proj_if_present(self, adapter_dir: Path | str | None) -> None:
        if not adapter_dir:
            return
        p = Path(adapter_dir) / "img_proj.pt"
        if p.exists() and self.img_proj is not None:
            self.img_proj.load_state_dict(load_torch_checkpoint(p))

    def _render_prompt_text(self, record: dict) -> str:
        """User-turn text from the shared v2 builder (opt-in via prompt_config).

        For qformer modes the returned string already contains the 32
        ``<qformer_soft_token>`` placeholders; for native modes it is the
        instruction text only (pixels are attached separately). Train and
        inference both call this, so the user turn is identical by construction.
        """
        context = context_from_record(
            record,
            visual_mode=self.prompt_config.visual_mode,
            qformer_token_count=NUM_IMG_TOKENS,
            prompt_version=self.prompt_config.version,
        )
        return (
            PromptBuilder(self.prompt_config)
            .build(context)
            .user_text(self.img_token)
        )

    def _chat_texts(self, record: dict, prompt_style: str) -> tuple[str, str]:
        if self.prompt_config is None and prompt_style != self.legacy_prompt_style:
            # The caller's literal and the instance's style must agree, or a run
            # would train on one wording and generate (and record) another.
            raise ValueError(
                f"prompt_style {prompt_style!r} does not match this model's "
                f"legacy_prompt_style {self.legacy_prompt_style!r}"
            )
        target = str(record["ref"]).strip()
        if self.family != "medgemma":
            prompt = build_prompt(record["pred_groups"], self.img_token, prompt_style,
                                  record.get("context")) + "\nASSISTANT:"
            return prompt, prompt + " " + target + (self.tokenizer.eos_token or "")
        content: list[dict[str, Any]] = []
        if self.image_mode in NATIVE_PIXEL_MODES:
            # Any mode that feeds MedGemma's own vision tower must go through
            # _native_chat_inputs, which embeds the real PIL image so the
            # processor expands the image tokens identically for prompt and
            # full chat. Rendering to a string here would produce a different
            # image-token prefix and unmask prompt tokens during training.
            raise RuntimeError(
                f"_chat_texts is the string path; image_mode={self.image_mode!r} "
                "must use _native_chat_inputs"
            )
        if self.prompt_config is not None:
            instruction = self._render_prompt_text(record)
        else:
            instruction = build_prompt(record["pred_groups"], self.img_token, prompt_style,
                                       record.get("context"))
        content.append({"type": "text", "text": instruction})
        prompt_messages = [{"role": "user", "content": content}]
        full_messages = prompt_messages + [
            {"role": "assistant", "content": [{"type": "text", "text": target}]}
        ]
        prompt = self.processor.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True
        )
        full = self.processor.apply_chat_template(
            full_messages, tokenize=False, add_generation_prompt=False
        )
        return prompt, full

    @staticmethod
    def _load_rgb(record: dict) -> Image.Image:
        image_path = Path(str(record.get("image_path", "")))
        if not image_path.is_file():
            raise FileNotFoundError(f"native-image input is unavailable: {image_path.name}")
        with Image.open(image_path) as image:
            return image.convert("RGB").copy()

    def _native_messages(self, record: dict, *, include_target: bool) -> list[dict[str, Any]]:
        """Build MedGemma messages with the real image object embedded.

        ``AutoProcessor.apply_chat_template`` is the supported MedGemma path:
        it expands image tokens consistently for both prompt and full chat.
        Rendering text first and then calling the processor can produce a
        different image-token prefix, which would accidentally unmask prompt
        tokens during supervised fine tuning.
        """
        instruction = (
            self._render_prompt_text(record)
            if self.prompt_config is not None
            else build_native_instruction()
        )
        content: list[dict[str, Any]] = [
            {"type": "image", "image": self._load_rgb(record)},
            {"type": "text", "text": instruction},
        ]
        messages: list[dict[str, Any]] = [{"role": "user", "content": content}]
        if include_target:
            messages.append(
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": str(record["ref"]).strip()}],
                }
            )
        return messages

    def _native_chat_inputs(
        self,
        record: dict,
        *,
        include_target: bool,
        add_generation_prompt: bool,
        max_length: int,
    ):
        return self.processor.apply_chat_template(
            self._native_messages(record, include_target=include_target),
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            return_dict=True,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )

    def encode_train_example(self, record: dict, prompt_style: str, max_length: int = 768) -> dict:
        tokenize_kwargs = dict(
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            add_special_tokens=False,
        )
        if self.image_mode in NATIVE_PIXEL_MODES:
            prompt_encoded = self._native_chat_inputs(
                record,
                include_target=False,
                add_generation_prompt=True,
                max_length=max_length,
            )
            encoded = self._native_chat_inputs(
                record,
                include_target=True,
                add_generation_prompt=False,
                max_length=max_length,
            )
            prompt_ids = prompt_encoded["input_ids"][0].tolist()
        else:
            prompt, full = self._chat_texts(record, prompt_style)
            encoded = self.tokenizer(full, **tokenize_kwargs)
            prompt_ids = self.tokenizer(
                prompt,
                truncation=True,
                max_length=max_length,
                add_special_tokens=False,
            ).input_ids
        full_ids = encoded["input_ids"][0].tolist()
        # This sequence is not padded yet. In Gemma-family tokenizers PAD may
        # equal EOS, so masking by token value here would remove the target EOS.
        labels = masked_label_ids(full_ids, prompt_ids)
        if not any(label != -100 for label in labels):
            raise ValueError("target was completely truncated; increase max_length")
        item = {key: value[0] for key, value in encoded.items() if torch.is_tensor(value)}
        item["labels"] = torch.tensor(labels, dtype=torch.long)
        if self.image_mode in SOFT_TOKEN_MODES:
            item["qformer_embs"] = record["qformer_embs"].float()
        return item

    def collate_train(self, records: list[dict], max_length: int = 768) -> dict[str, torch.Tensor]:
        items = [
            self.encode_train_example(record, self.legacy_prompt_style, max_length)
            for record in records
        ]
        sequence_keys = {"input_ids", "attention_mask", "token_type_ids", "labels"}
        max_len = max(item["input_ids"].shape[0] for item in items)
        batch: dict[str, torch.Tensor] = {}
        for key in sequence_keys:
            if key not in items[0]:
                continue
            pad_value = -100 if key == "labels" else (self.tokenizer.pad_token_id if key == "input_ids" else 0)
            padded = []
            for item in items:
                tensor = item[key]
                padding = torch.full((max_len - tensor.shape[0],), pad_value, dtype=tensor.dtype)
                padded.append(torch.cat([tensor, padding]))
            batch[key] = torch.stack(padded)
        # Stack every non-sequence tensor, whatever it is. The combined mode
        # carries BOTH pixel_values and qformer_embs, so the old
        # qformer-or-everything-else branch would have dropped one of them.
        for key in items[0]:
            if key not in sequence_keys:
                batch[key] = torch.stack([item[key] for item in items])
        return batch

    def _forward_batch(self, batch: dict[str, torch.Tensor]):
        moved = {
            key: (
                value.to(self.device, dtype=self.dtype, non_blocking=True)
                if value.is_floating_point()
                else value.to(self.device, non_blocking=True)
            )
            for key, value in batch.items()
        }
        qformer = moved.pop("qformer_embs", None)
        old_embedding = None
        wrapped = None
        if self.image_mode in SOFT_TOKEN_MODES:
            projected = self.img_proj(qformer.float())
            old_embedding = self.model.get_input_embeddings()
            wrapped = SoftTokenEmbeddingWrapper(
                old_embedding, self.img_token_id, projected, NUM_IMG_TOKENS
            )
        if wrapped is not None and old_embedding is not None:
            self.model.set_input_embeddings(wrapped)
        try:
            return self.model(**moved)
        finally:
            if old_embedding is not None:
                self.model.set_input_embeddings(old_embedding)

    @torch.no_grad()
    def evaluate_loss(self, records: list[dict], batch_size: int, max_length: int) -> float:
        if not records:
            return float("nan")
        self.model.eval()
        if self.img_proj is not None:
            self.img_proj.eval()
        loader = DataLoader(
            RecordDataset(records),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=lambda rows: self.collate_train(rows, max_length),
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )
        weighted_loss, examples = 0.0, 0
        for batch in tqdm(loader, desc=f"{self.family} {self.image_mode} val loss"):
            output = self._forward_batch(batch)
            current = int(batch["input_ids"].shape[0])
            weighted_loss += float(output.loss.detach().float().cpu()) * current
            examples += current
        return weighted_loss / max(examples, 1)

    def train_fine(
        self,
        records: list[dict],
        out_dir: Path,
        epochs: int,
        lr: float | None = None,
        grad_accum: int = 8,
        *,
        val_records: list[dict] | None = None,
        batch_size: int = 2,
        lora_lr: float | None = None,
        projector_lr: float = 1e-3,
        weight_decay: float = 0.01,
        warmup_ratio: float = 0.03,
        max_grad_norm: float = 1.0,
        max_length: int = 768,
        patience: int = 2,
        seed: int = SEED,
        resume_state: str | Path | None = None,
        save_every_updates: int = 0,
    ) -> dict:
        if not records:
            raise ValueError("training records are empty")
        lora_lr = float(lora_lr if lora_lr is not None else (lr if lr is not None else 1e-4))
        model_params = [p for p in self.model.parameters() if p.requires_grad]
        param_groups = [{"params": model_params, "lr": lora_lr, "weight_decay": weight_decay}]
        if self.img_proj is not None:
            param_groups.append(
                {"params": list(self.img_proj.parameters()), "lr": projector_lr, "weight_decay": weight_decay}
            )
        params = [param for group in param_groups for param in group["params"]]
        optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999))
        generator = torch.Generator().manual_seed(seed)
        loader = DataLoader(
            RecordDataset(records),
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
            collate_fn=lambda rows: self.collate_train(rows, max_length),
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )
        updates_per_epoch = math.ceil(len(loader) / grad_accum)
        total_updates = max(1, updates_per_epoch * epochs)
        warmup_steps = int(round(total_updates * warmup_ratio))
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_updates)
        start_epoch, global_step, best_val, bad_epochs = 0, 0, float("inf"), 0
        if resume_state:
            state_path = Path(resume_state)
            if state_path.is_dir():
                state_path = state_path / "trainer_state.pt"
            if state_path.is_file():
                state = load_torch_checkpoint(state_path)
                optimizer.load_state_dict(state["optimizer"])
                scheduler.load_state_dict(state["scheduler"])
                start_epoch = int(state.get("epoch", -1)) + 1
                global_step = int(state.get("global_step", 0))
                best_val = float(state.get("best_val_loss", float("inf")))
                bad_epochs = int(state.get("bad_epochs", 0))
                if state.get("data_generator_state") is not None:
                    generator.set_state(state["data_generator_state"])
                if state.get("torch_rng_state") is not None:
                    torch.set_rng_state(state["torch_rng_state"])
                if torch.cuda.is_available() and state.get("cuda_rng_state") is not None:
                    torch.cuda.set_rng_state_all(state["cuda_rng_state"])
                print(f"[train] resumed optimizer/scheduler at epoch={start_epoch} step={global_step}")

        self.assert_vision_tower_frozen()
        parameters = self.parameter_report()
        print(
            f"[params] trainable={parameters['trainable_parameters']:,} "
            f"lora={parameters['lora_parameters']:,} "
            f"projector={parameters['projector_parameters']:,} "
            f"({parameters['trainable_fraction'] * 100:.4f}% of {parameters['total_parameters']:,})",
            flush=True,
        )
        training_config = {
            "parameters": parameters,
            "epochs": epochs,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "effective_batch_size": batch_size * grad_accum,
            "lora_lr": lora_lr,
            "projector_lr": projector_lr if self.img_proj is not None else None,
            "finding_tokens": "off",  # constant since the branch was removed (2026-11-27)
            "weight_decay": weight_decay,
            "warmup_ratio": warmup_ratio,
            "max_grad_norm": max_grad_norm,
            "max_length": max_length,
            "train_samples": len(records),
            "val_samples": len(val_records or []),
        }
        last_dir = out_dir / "checkpoints" / "last"
        for epoch in range(start_epoch, epochs):
            self.model.train()
            if self.img_proj is not None:
                self.img_proj.train()
            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            progress = tqdm(loader, desc=f"{self.family} {self.image_mode} train {epoch + 1}/{epochs}")
            for batch_index, batch in enumerate(progress):
                output = self._forward_batch(batch)
                raw_loss = output.loss
                divisor = accumulation_window_size(batch_index, len(loader), grad_accum)
                (raw_loss / divisor).backward()
                running_loss += float(raw_loss.detach().float().cpu())
                end_window = (batch_index + 1) % grad_accum == 0 or batch_index + 1 == len(loader)
                if end_window:
                    torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    if save_every_updates and global_step % save_every_updates == 0:
                        # RECOVERY ARTIFACT, not a resume point. save_adapter is
                        # otherwise called only after the batch loop ends, so a
                        # single epoch over the full 176k-record cohort runs
                        # ~70 h with nothing on disk, and a hang at hour 69
                        # loses all of it. This machine has a documented
                        # history of hard hangs, so that is not a theoretical
                        # risk.
                        #
                        # ⚠ Resuming from this still restarts the epoch:
                        # ``resume_state`` sets start_epoch = epoch + 1 and
                        # nothing skips the batches already seen. What it
                        # saves is the trained ADAPTER, which is the expensive
                        # part; status="in_progress" marks it so a partial
                        # adapter is never mistaken for a finished run.
                        self.save_adapter(
                            last_dir,
                            status="in_progress",
                            trainer_state={
                                "epoch": epoch,
                                "global_step": global_step,
                                "best_val_loss": best_val,
                                "bad_epochs": bad_epochs,
                                "optimizer": optimizer.state_dict(),
                                "scheduler": scheduler.state_dict(),
                                "data_generator_state": generator.get_state(),
                                "torch_rng_state": torch.get_rng_state(),
                                "cuda_rng_state": (
                                    torch.cuda.get_rng_state_all()
                                    if torch.cuda.is_available() else None
                                ),
                            },
                            training_config=training_config,
                        )
                        print(
                            f"[train] recovery checkpoint at update {global_step} "
                            f"(epoch {epoch + 1}, batch {batch_index + 1}/{len(loader)})",
                            flush=True,
                        )
                progress.set_postfix(loss=f"{float(raw_loss.detach().float().cpu()):.4f}")

            train_loss = running_loss / max(len(loader), 1)
            val_loss = self.evaluate_loss(val_records or [], batch_size, max_length)
            score = val_loss if math.isfinite(val_loss) else train_loss
            improved = score < best_val
            if improved:
                best_val, bad_epochs = score, 0
            else:
                bad_epochs += 1
            trainer_state = {
                "epoch": epoch,
                "global_step": global_step,
                "best_val_loss": best_val,
                "bad_epochs": bad_epochs,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "data_generator_state": generator.get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            }
            self.save_adapter(
                last_dir,
                status="resumable",
                trainer_state=trainer_state,
                training_config=training_config,
            )
            if improved:
                self.save_adapter(
                    out_dir,
                    status="complete",
                    trainer_state=trainer_state,
                    training_config=training_config,
                )
            print(
                f"[epoch {epoch + 1}] train_loss={train_loss:.5f} "
                f"val_loss={val_loss:.5f} best={best_val:.5f}"
            )
            if bad_epochs >= patience:
                print(f"[train] early stopping after {bad_epochs} non-improving epoch(s)")
                break
        if not adapter_is_complete(out_dir, self.image_mode):
            # Covers a resume taken after the last-epoch checkpoint was written
            # but before the best-checkpoint promotion completed.
            recovery_state = {
                "epoch": max(start_epoch - 1, 0),
                "global_step": global_step,
                "best_val_loss": best_val,
                "bad_epochs": bad_epochs,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "data_generator_state": generator.get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            }
            self.save_adapter(
                out_dir,
                status="complete",
                trainer_state=recovery_state,
                training_config=training_config,
            )
        return {"global_step": global_step, "best_val_loss": best_val, **training_config}

    @torch.no_grad()
    def generate(
        self,
        record: dict,
        prompt_style: str,
        max_new_tokens: int,
        *,
        no_repeat_ngram_size: int | None = None,
        repetition_penalty: float | None = None,
        num_beams: int = 1,
        length_penalty: float | None = None,
    ) -> str:
        """Greedy decode by default; beam search when ``num_beams > 1``.

        Beam (2026-10-11): ``num_beams=4, length_penalty=2.0`` was chosen on val
        300 and measured once on test (n=2,800, v3 adapter): BERTScore +0.0083
        [+0.0037, +0.0129], ROUGE-L +0.0150, CIDEr +0.0439 over greedy. The
        defaults keep greedy, so every recorded number stays reproducible. Soft
        and finding tokens are repeated per beam, since the wrappers check one
        projection per row of the (beam-expanded) batch.

        Both anti-repetition knobs default to OFF.

        Off is deliberate: every Stage-2 number already recorded was produced
        without them, and switching a default here would silently make those
        results irreproducible. Callers opt in.

        Measured on the 3,102-study test split, fraction of reports containing
        at least one repeated n-gram -- real reports against arm A's output:

            n=3  22.0% real / 59.3% generated
            n=4   6.7% / 51.5%
            n=5   2.4% / 44.6%      <- the usable operating point
            n=6   1.2% / 41.9%

        So `no_repeat_ngram_size=5` constrains 1 real report in 40 while
        catching 45% of generated ones. Below 5 the constraint starts charging
        radiologists for ordinary phrasing ("there is no evidence of ..."
        twice in one report is normal); at 3 it would hit one report in five.
        """
        return self._generate_texts(
            record,
            prompt_style,
            max_new_tokens,
            no_repeat_ngram_size=no_repeat_ngram_size,
            repetition_penalty=repetition_penalty,
            num_beams=num_beams,
            length_penalty=length_penalty,
        )[0]

    def _generate_texts(
        self,
        record: dict,
        prompt_style: str,
        max_new_tokens: int,
        *,
        no_repeat_ngram_size: int | None = None,
        repetition_penalty: float | None = None,
        num_beams: int = 1,
        length_penalty: float | None = None,
    ) -> list[str]:
        """Body of ``generate``: the decoded sequence(s) ``model.generate`` returns.

        One for greedy and beam (``generate`` takes ``[0]``). The sampled-candidate
        path (MBR, 2026-10-14) was removed on 2026-11-27; the greedy/beam kwargs are
        unchanged by that.
        """
        self.model.eval()
        if self.img_proj is not None:
            self.img_proj.eval()
        if self.image_mode in NATIVE_PIXEL_MODES:
            encoded = self._native_chat_inputs(
                record,
                include_target=False,
                add_generation_prompt=True,
                max_length=768,
            )
        else:
            prompt, _ = self._chat_texts(record, prompt_style)
            encoded = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=768,
                add_special_tokens=False,
            )
        input_ids = encoded["input_ids"].to(self.device)
        model_inputs = {
            key: (
                value.to(self.device, dtype=self.dtype)
                if value.is_floating_point()
                else value.to(self.device)
            )
            for key, value in encoded.items()
            if torch.is_tensor(value)
        }
        num_beams = max(int(num_beams), 1)
        num_returned = 1
        # HF expands the batch by num_beams for beam search; the soft-token
        # wrapper checks one projection per row of that expanded batch.
        expand = num_beams
        old_embedding = None
        wrapped = None
        if self.image_mode in SOFT_TOKEN_MODES:
            qformer = record["qformer_embs"].unsqueeze(0).to(self.device, dtype=torch.float32)
            projected = self.img_proj(qformer)
            if expand > 1:
                projected = projected.repeat_interleave(expand, dim=0)
            old_embedding = self.model.get_input_embeddings()
            wrapped = SoftTokenEmbeddingWrapper(
                old_embedding, self.img_token_id, projected, NUM_IMG_TOKENS
            )
        if wrapped is not None and old_embedding is not None:
            self.model.set_input_embeddings(wrapped)
        try:
            generation_config = getattr(self.model, "generation_config", None)
            eos_token_id = getattr(generation_config, "eos_token_id", None)
            if eos_token_id is None:
                eos_token_id = self.tokenizer.eos_token_id
            generate_kwargs = {
                **model_inputs,
                "max_new_tokens": max_new_tokens,
                "num_beams": num_beams,
                "do_sample": False,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": eos_token_id,
                "use_cache": True,
                "return_dict_in_generate": False,
            }
            # Stop the model spending probability mass on the soft-token
            # placeholder; None (native/text-only) leaves generation unchanged.
            bad_words = soft_token_bad_words_ids(
                self.img_token_id if self.image_mode in SOFT_TOKEN_MODES else None
            )
            if bad_words is not None:
                generate_kwargs["bad_words_ids"] = bad_words
            # Anti-repetition controls remain absent unless a caller asks.
            # Model-specific stop tokens above apply independently of them.
            if no_repeat_ngram_size:
                generate_kwargs["no_repeat_ngram_size"] = int(no_repeat_ngram_size)
            if repetition_penalty:
                generate_kwargs["repetition_penalty"] = float(repetition_penalty)
            if num_beams > 1 and length_penalty is not None:
                generate_kwargs["length_penalty"] = float(length_penalty)
            sequences = self.model.generate(**generate_kwargs)
        finally:
            if old_embedding is not None:
                self.model.set_input_embeddings(old_embedding)
        texts = []
        for seq in sequences[:num_returned]:
            gen_ids = seq[input_ids.shape[1] :] if seq.shape[0] > input_ids.shape[1] else seq
            texts.append(clean_text(self.tokenizer.decode(gen_ids, skip_special_tokens=True)))
        return texts
