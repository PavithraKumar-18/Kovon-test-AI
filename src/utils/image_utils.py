"""
Generic image-handling helpers.

Pulled out of documentRouter.py -- resizing an oversized raster image has
nothing to do with documents specifically, so it takes its thresholds as
parameters rather than importing document-parsing config directly. Any
future feature that needs "shrink this image before sending it somewhere
slow" can reuse this without pulling in the document-parsing package.
"""

import logging
from io import BytesIO

from PIL import Image

logger = logging.getLogger("image-utils")


def resize_image_if_needed(
    file_bytes: bytes,
    content_type: str,
    resizable_content_types: set,
    max_dimension: int,
):
    """Downscale an oversized raster image so its longer edge is at most
    max_dimension. Content types not in resizable_content_types (e.g.
    application/pdf) pass through untouched. On any failure, returns the
    original bytes/content_type rather than raising -- callers get a
    usable fallback instead of a hard error over an image-processing hiccup.

    Returns (file_bytes, content_type) -- content_type changes to
    "image/jpeg" if a resize actually happened, since the output is
    always re-encoded as JPEG.
    """
    if content_type not in resizable_content_types:
        return file_bytes, content_type

    try:
        img = Image.open(BytesIO(file_bytes))
        width, height = img.size

        if max(width, height) <= max_dimension:
            return file_bytes, content_type

        ratio = max_dimension / max(width, height)
        new_size = (max(1, int(width * ratio)), max(1, int(height * ratio)))

        img = img.convert("RGB")
        resized = img.resize(new_size, Image.LANCZOS)

        buffer = BytesIO()
        resized.save(buffer, format="JPEG", quality=90)
        logger.info(f"Resized image {width}x{height} -> {new_size[0]}x{new_size[1]}")
        return buffer.getvalue(), "image/jpeg"
    except Exception as e:
        logger.warning(f"Image resize failed, using original bytes/content_type: {e}")
        return file_bytes, content_type
