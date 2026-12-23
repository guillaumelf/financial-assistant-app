"""Images attached to an agent question: preparation, model choice and message format.

An image is attached to the user's message only for the turn it is sent in (Ollama-style
``images`` field: base64 strings). Later turns keep a text placeholder (and the answer that
described it), so a picture does not eat the context window of every following question.

If the chosen model cannot read images, the question is routed to a vision model: the
configured OpenRouter ``vision_model`` in the cloud, or an installed Ollama model with the
``vision`` capability locally.
"""

from __future__ import annotations

import base64
import io
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from PIL import Image, UnidentifiedImageError

logger = logging.getLogger(__name__)

IMAGE_TYPES = ("png", "jpg", "jpeg", "webp", "gif")
MAX_IMAGES = 4
MAX_UPLOAD_MB = 10
MAX_SIDE_PX = 1568  # larger pictures cost more tokens without helping the model much
IMAGE_TOKENS = 1100  # rough context cost of one image, for the history budget

_SIGNATURES = (
    (b"\x89PNG", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF8", "image/gif"),
    (b"RIFF", "image/webp"),
)


class ImageError(ValueError):
    """The file is not a readable image."""


@dataclass(frozen=True)
class Attachment:
    """A prepared image: display bytes and the base64 payload sent to the model."""

    name: str
    mime: str
    data: bytes

    @property
    def b64(self) -> str:
        return base64.b64encode(self.data).decode("ascii")


def prepare_image(name: str, raw: bytes, max_side: int = MAX_SIDE_PX) -> Attachment:
    """Check that ``raw`` is an image and shrink it to ``max_side`` pixels (PNG kept for
    screenshots and charts with transparency, JPEG for photos). The first frame of an
    animated GIF is used."""
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageError(f"{name}: not a readable image") from exc
    fmt = (img.format or "").upper()
    if max(img.size) <= max_side and fmt in ("PNG", "JPEG"):
        return Attachment(name, f"image/{fmt.lower()}", raw)
    img.thumbnail((max_side, max_side))
    keep_png = fmt in ("PNG", "GIF") or img.mode in ("RGBA", "LA", "P")
    out = io.BytesIO()
    if keep_png:
        img.save(out, format="PNG", optimize=True)
        return Attachment(name, "image/png", out.getvalue())
    img.convert("RGB").save(out, format="JPEG", quality=85)
    return Attachment(name, "image/jpeg", out.getvalue())


def sniff_mime(b64: str) -> str:
    """MIME type of a base64 image from its first bytes (PNG when unknown)."""
    head = base64.b64decode(b64[:24] + "=" * (-len(b64[:24]) % 4), validate=False)
    for signature, mime in _SIGNATURES:
        if head.startswith(signature):
            return mime
    return "image/png"


def placeholder(names: Sequence[str]) -> str:
    """Text kept in the history instead of the images once their turn is over."""
    return f"[Attached image{'s' if len(names) > 1 else ''}: {', '.join(names)}]"


def attach_images(history: list[dict[str, Any]], images: Sequence[Attachment]) -> None:
    """Add ``images`` to the last user message of ``history`` (the current question)."""
    if not images:
        return
    for message in reversed(history):
        if message.get("role") == "user":
            message["images"] = [a.b64 for a in images]
            return


# ---------------------------------------------------------------------------
# Model choice
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VisionChoice:
    model: str  # model to use for this turn ("" = none can read images)
    switched: bool  # True when it differs from the model chosen in the sidebar


def cloud_vision_model(
    selected: str, image_capable: Mapping[str, bool], config: Mapping[str, Any]
) -> VisionChoice:
    """The selected OpenRouter model if it reads images, else the configured vision model.
    ``image_capable``: model id -> accepts images (from the live model list)."""
    if image_capable.get(selected):
        return VisionChoice(selected, False)
    fallback = str(config.get("vision_model") or "")
    return VisionChoice(fallback, bool(fallback) and fallback != selected)


def local_vision_model(
    selected: str, capabilities: Mapping[str, Sequence[str]], preferred: Sequence[str] = ()
) -> VisionChoice:
    """The selected Ollama model if it has the ``vision`` capability, else a preferred or
    the first installed vision model (``""`` if none). ``capabilities``: name -> caps."""
    if "vision" in capabilities.get(selected, ()):
        return VisionChoice(selected, False)
    vision = [name for name, caps in capabilities.items() if "vision" in caps]
    for pref in preferred:
        for name in vision:
            if name.startswith(pref):
                return VisionChoice(name, True)
    return VisionChoice(vision[0], True) if vision else VisionChoice("", False)
