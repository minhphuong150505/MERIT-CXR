# `src/merit_cxr/prompts/`
> Cây gói `merit_cxr` từ 0.2.0 (refactor 2026-12-05, quyết định [D-032](../../../_meta/DECISIONS.md#d-032--tái-cấu-trúc-thành-gói-srcmerit_cxr-2026-12-05)). Mô tả một dòng lấy từ docstring của file. File có trang chi tiết thì có link; cột cuối là đường dẫn cũ, nay chỉ còn là shim.

← [`src/merit_cxr/`](../_index.md)

## File

| File | Mô tả | Trang chi tiết | Thay cho (shim) |
|---|---|---|---|
| `__init__.py` | Stage-2 prompt builder: one shared, versioned, torch-free prompt entry point. | — | — |
| `builder.py` | ``PromptBuilder`` — the single Stage-2 prompt entry point for train and inference. | [doc](builder.py.doc.md) | `stage2/prompts/builder.py` |
| `ontology.py` | Canonical abnormality ontology for Stage-2 prompt construction. | [doc](ontology.py.doc.md) | `stage2/prompts/ontology.py` |
| `paper_templates.py` | Legacy META-CXR paper & MERIT-CXR paper_context prompt templates. | — | — |
| `policies.py` | Policy enums and the selection logic that turns Stage-1 classes into prompt text. | [doc](policies.py.doc.md) | `stage2/prompts/policies.py` |
| `records.py` | Map a plain Stage-2 record dict to a ``PromptContext``. | [doc](records.py.doc.md) | `stage2/prompts/records.py` |
| `schemas.py` | Typed inputs/outputs for the Stage-2 prompt builder. | [doc](schemas.py.doc.md) | `stage2/prompts/schemas.py` |
| `templates.py` | Versioned prompt text fragments and template hashing. | [doc](templates.py.doc.md) | `stage2/prompts/templates.py` |
| `validation.py` | ``PromptConfig`` — the validated, hashable configuration for a prompt run. | [doc](validation.py.doc.md) | `stage2/prompts/validation.py` |
