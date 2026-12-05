# `src/merit_cxr/training/stage2/`
> Cây gói `merit_cxr` từ 0.2.0 (refactor 2026-12-05, quyết định [D-032](../../../../_meta/DECISIONS.md#d-032--tái-cấu-trúc-thành-gói-srcmerit_cxr-2026-12-05)). Mô tả một dòng lấy từ docstring của file. File có trang chi tiết thì có link; cột cuối là đường dẫn cũ, nay chỉ còn là shim.

← [`src/merit_cxr/training/`](../_index.md)

## File

| File | Mô tả | Trang chi tiết | Thay cho (shim) |
|---|---|---|---|
| `__init__.py` | Stage-2 MedGemma QLoRA training, pipeline modes, and oracle-mix cue sampling. | — | — |
| `cue_sampling.py` | Training-time cues from the TRUE CheXpert labels, mixed with the model's own. | [doc](cue_sampling.py.doc.md) | `training/dataio/oracle_cues.py` |
| `engine.py` | Stage-2 reporting engine, Stage-1 record extraction, and NLG evaluation. | [doc](engine.py.doc.md) | `training/train_eval_figure9_llm_variants_200.py` |
| `pipeline_modes.py` | Explicit pipeline-mode names for Stage 2. | [doc](pipeline_modes.py.doc.md) | `training/pipeline_modes.py` |
| `trainer.py` | Full-data MedGemma QLoRA pipeline for META-CXR Stage 2. | [doc](trainer.py.doc.md) | `training/run_medgemma_qlora.py` |
| `utils.py` | Small, dependency-free helpers shared by the Stage-2 training scripts. | [doc](utils.py.doc.md) | `training/stage2_utils.py` |
