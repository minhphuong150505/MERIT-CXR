# `src/merit_cxr/models/encoders/`
> Cây gói `merit_cxr` từ 0.2.0 (refactor 2026-12-05, quyết định [D-032](../../../../_meta/DECISIONS.md#d-032--tái-cấu-trúc-thành-gói-srcmerit_cxr-2026-12-05)). Mô tả một dòng lấy từ docstring của file. File có trang chi tiết thì có link; cột cuối là đường dẫn cũ, nay chỉ còn là shim.

← [`src/merit_cxr/models/`](../_index.md)

## Thư mục con

- [`biovil_t/`](biovil_t/_index.md)

## File

| File | Mô tả | Trang chi tiết | Thay cho (shim) |
|---|---|---|---|
| `__init__.py` | Frozen and fine-tunable vision backbones (BioViL-T, PubMedCLIP, MedCLIP-Swin, RadDINO). | — | — |
| `biovil_tokens.py` | Turn BioViL-T's projected patch grid into a token sequence. | [doc](biovil_tokens.py.doc.md) | `vision_encoders/biovil_tokens.py` |
| `feature_mask.py` | Per-encoder random token masking (META-CXR paper, Implementation section). | [doc](feature_mask.py.doc.md) | `vision_encoders/feature_mask.py` |
| `lora.py` | Minimal LoRA for ``nn.Linear`` (Hu et al. 2021), torch only -- the Stage-1 venv has no ``peft``. | [doc](lora.py.doc.md) | `vision_encoders/lora.py` |
| `medclip_swin.py` | MedCLIP Swin-Tiny: the Swin stream the META-CXR paper uses. | [doc](medclip_swin.py.doc.md) | `vision_encoders/swin/medclip_swin.py` |
| `pubmedclip.py` |  | [doc](pubmedclip.py.doc.md) | `vision_encoders/pubmedclip/pubmed_clip.py` |
| `rad_dino.py` | Rad-DINO vision encoder (DINOv2 ViT-B pretrained on chest X-rays). | [doc](rad_dino.py.doc.md) | `vision_encoders/rad_dino/rad_dino_encoder.py` |
| `shared_tokens.py` | The single place where per-encoder features become one visual token sequence. | [doc](shared_tokens.py.doc.md) | `vision_encoders/shared_visual_tokens.py` |
| `stream_adapter.py` | Trainable capacity on top of frozen encoder features. | [doc](stream_adapter.py.doc.md) | `vision_encoders/stream_adapter.py` |
| `swin.py` | Swin Transformer encoder wrapper used as an optional META-CXR branch. | [doc](swin.py.doc.md) | `vision_encoders/swin/swin_encoder.py` |
