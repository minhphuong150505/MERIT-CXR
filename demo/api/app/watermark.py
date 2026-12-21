"""Burn the research-use label into every Grad-CAM overlay before it leaves the API.

The label is drawn into the pixels (an opaque band at the top) and written as a PNG text chunk, so
it survives a "save image" of the overlay. Done here rather than in the browser because a
client-side label disappears with the page.
"""

from __future__ import annotations

import base64
from io import BytesIO

from PIL import Image, ImageDraw, ImageFont
from PIL.PngImagePlugin import PngInfo

# ASCII hyphen: Pillow's built-in font has no en dash glyph, and PNG tEXt chunks are Latin-1.
RESEARCH_LABEL = "RESEARCH OUTPUT - NOT FOR CLINICAL USE"
MIN_LONG_SIDE = 448
MAX_SIDE = 4096


def _font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except (TypeError, OSError):  # Pillow without FreeType: fixed bitmap font
        return ImageFont.load_default()


def stamp_research_label(png_base64: str) -> tuple[str, int, int, bool]:
    """Return ``(png_base64, width, height, zero_attribution)`` with the label burnt in.

    ``zero_attribution`` is measured before stamping (the band is opaque), so the viewer can still
    tell an honest all-zero map from a real one. Raises ValueError on an unreadable PNG.
    """
    try:
        with Image.open(BytesIO(base64.b64decode(png_base64, validate=True)), formats=["PNG"]) as source:
            if max(source.size) > MAX_SIDE:
                raise ValueError("heatmap is too large")
            image = source.convert("RGBA")
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("heatmap is not a readable PNG") from exc

    zero_attribution = image.getchannel("A").getextrema()[1] == 0
    width, height = image.size
    if max(width, height) < MIN_LONG_SIDE:
        # Coarse maps are upsampled so the label is legible; the viewer rescales anyway.
        scale = MIN_LONG_SIDE / max(width, height)
        image = image.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.NEAREST)
        width, height = image.size

    band = max(14, min(height // 4, round(height * 0.055)))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, width, band), fill=(17, 17, 17, 255))
    size = max(6, int(band * 0.62))
    font = _font(size)
    while size > 6 and draw.textlength(RESEARCH_LABEL, font=font) > width * 0.94:
        size -= 1
        font = _font(size)
    text_width = draw.textlength(RESEARCH_LABEL, font=font)
    left, top, _, bottom = draw.textbbox((0, 0), RESEARCH_LABEL, font=font)
    draw.text(((width - text_width) / 2 - left, (band - (bottom - top)) / 2 - top),
              RESEARCH_LABEL, font=font, fill=(255, 255, 255, 255))

    info = PngInfo()
    info.add_text("Disclaimer", RESEARCH_LABEL)
    info.add_text("Comment", RESEARCH_LABEL)
    buffer = BytesIO()
    image.save(buffer, format="PNG", pnginfo=info, optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii"), width, height, zero_attribution
