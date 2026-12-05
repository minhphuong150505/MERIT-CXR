"""Legacy META-CXR paper & MERIT-CXR paper_context prompt templates.

Preserves byte-for-byte parity with the META-CXR reference ``paper`` prompt
(pinned by ``tests/test_prompt_style.py``) and the MERIT-CXR ``paper_context``
prompt (clinical indication + prior FINDINGS).
"""

from __future__ import annotations

from collections.abc import Mapping

from merit_cxr.cues.rules import format_findings
from merit_cxr.training.stage2.utils import native_findings_instruction

NUM_IMG_TOKENS = 32

PROMPT_STYLE_FINE = "fine"
PROMPT_STYLE_PAPER = "paper"
PROMPT_STYLE_PAPER_CONTEXT = "paper_context"
LEGACY_PROMPT_STYLES = (PROMPT_STYLE_FINE, PROMPT_STYLE_PAPER, PROMPT_STYLE_PAPER_CONTEXT)
PAPER_PROMPT_STYLES = (PROMPT_STYLE_PAPER, PROMPT_STYLE_PAPER_CONTEXT)


def image_block(img_token: str) -> str:
    return " ".join([img_token] * NUM_IMG_TOKENS)


def build_instruction(
    groups: Mapping[str, list[str]],
    prompt_style: str = PROMPT_STYLE_FINE,
    context: dict | None = None,
) -> str:
    if prompt_style not in LEGACY_PROMPT_STYLES:
        raise ValueError(f"prompt_style must be one of {LEGACY_PROMPT_STYLES}, got {prompt_style!r}")
    findings = format_findings(groups)
    if prompt_style == PROMPT_STYLE_PAPER_CONTEXT:
        from merit_cxr.data.context import format_context_lines

        return (
            f"{format_context_lines(context)}\n\n"
            f"Abnormality information: {findings}\n\n"
            "Act as an expert radiologist. Using the clinical context, the structured abnormality "
            "information and the image-derived features above, write the *Findings* section of a "
            "chest X-ray report.\n\n"
            "- Do not invent findings. Describe abnormalities supported by the image features and "
            "the abnormality information.\n"
            "- When previous study findings are given, state what is unchanged, new or resolved; "
            "when none are given, do not refer to a prior study.\n"
            "- Do not repeat the same information using different wording.\n"
            "- Use a single, fluent paragraph in formal radiological style.\n"
            "- Use cautious and precise language if uncertain abnormalities are present.\n"
            "- Avoid enumeration, bullet points, and speculative phrases.\n"
            "- The report should reflect the clinical tone and structure of professionally "
            "written reports.\n\n"
            "Return only the generated findings text."
        )
    if prompt_style == PROMPT_STYLE_FINE:
        return (
            f"Abnormality information: {findings}\n\n"
            "Act as an expert radiologist. Write only the Findings section of a chest "
            "X-ray report as one concise clinical paragraph. Do not invent facts, add "
            "an Impression section, or repeat the structured findings."
        )
    return (
        f"Abnormality information: {findings}\n\n"
        "Act as an expert radiologist. Using only the structured abnormality information and the image-derived features above, "
        "write the *Findings* section of a chest X-ray report.\n\n"
        "- Do not invent findings. Only describe abnormalities explicitly provided in the 'Abnormality information'.\n"
        "- Do not repeat the same information using different wording.\n"
        "- Use a single, fluent paragraph in formal radiological style.\n"
        "- Use cautious and precise language if uncertain abnormalities are present.\n"
        "- Avoid enumeration, bullet points, and speculative phrases.\n"
        "- The report should reflect the clinical tone and structure of professionally written reports.\n\n"
        "Return only the generated findings text."
    )


def build_native_instruction() -> str:
    """Prompt the native MedGemma baseline from pixels alone."""
    return native_findings_instruction()


def build_prompt(
    groups: Mapping[str, list[str]],
    img_token: str,
    prompt_style: str,
    context: dict | None = None,
) -> str:
    """Legacy/plain-text prompt used by soft-token MedGemma and paper reproductions."""
    return (
        f"Image information: {image_block(img_token)}.\n\n"
        f"{build_instruction(groups, prompt_style, context)}"
    )
