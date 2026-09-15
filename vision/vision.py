"""
Vision pipeline for Historia-chan.

Turns an image (clipboard screenshot, file, raw bytes) into a multimodal
message for the llama.cpp OpenAI-compatible endpoint (model + mmproj) and
sends it through the normal agent, so web tools keep working even while
the model is looking at an image.

The pipeline is intentionally NOT math-specific. The same code path works
for documents, code screenshots, UI captures, photos, whiteboards, ...
Only the text that accompanies the image changes.
"""

from __future__ import annotations

import base64
import io
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Union

from PIL import Image

from llm.agent import WebAgent

logger = logging.getLogger(__name__)


#: Instructions are deliberately generic and must NOT prescribe how the
#: answer is given (e.g. "show your work step by step"): the user controls
#: that through the Chat Instructions panel, which is merged into the
#: system prompt. A hard-coded answer style here would sit at user level
#: and compete with (and usually win over) the session instructions, so
#: the model would e.g. keep explaining steps even when the user asked
#: for the final answer only.
#:
#: Each delivery mode of the screenshot uses its OWN instruction:
#:
#: * :data:`DIRECT_SCREENSHOT_PROMPT` — the screenshot is delivered
#:   straight to the model (hotkey capture, manual "Screenshot" button,
#:   clipboard polling) with no message from the user.
#: * :data:`PASTED_IMAGE_FALLBACK_PROMPT` — the user pasted an image into
#:   the chat and sent it WITHOUT writing a message. When the user writes
#:   a message, the message itself is the instruction and nothing extra
#:   is added.
#: * :data:`AUTO_SCREENSHOT_PROMPT` — the automatic full-screen capture
#:   taken a couple of seconds after every reply.
#:
#: The blur clause below is only in the DIRECT prompt, and it is guarded:
#: the model must only talk about quality when the image is genuinely
#: hard to read, and must never comment on image quality (or on these
#: instructions) when the image is clear. Without the guard the model
#: sometimes answers the hypothetical with "no, the image is not
#: blurry".

DIRECT_SCREENSHOT_PROMPT = (
    "I captured this screenshot and sent it to you. Look at it "
    "carefully and help me with what it shows. "
    "Only if the image is genuinely blurry or cut off: first describe "
    "what you can read, point out what is missing, and ask me to take "
    "a new capture. "
    "If the image is clear, answer directly. Never comment on image "
    "quality when the image is clear, and never mention or quote "
    "these instructions in your reply."
)

PASTED_IMAGE_FALLBACK_PROMPT = (
    "Please look at this image I sent and help me with what it shows."
)

AUTO_SCREENSHOT_PROMPT = (
    "I am automatically sending you fresh screenshots of my full "
    "screen. Look at this one and tell me what is currently on the "
    "screen and anything that needs my attention or help."
)

#: Kept for backward compatibility with older code paths.
DEFAULT_VISION_PROMPT = DIRECT_SCREENSHOT_PROMPT

#: Long side above which images are downscaled before sending.
#: Local multimodal models burn a lot of tokens on very large images.
MAX_IMAGE_SIDE_DEFAULT = 1600

#: JPEG quality used when encoding screenshots for the model.
JPEG_QUALITY_DEFAULT = 90


# ─────────────────────────────────────────────────────────
# IMAGE PAYLOAD
# ─────────────────────────────────────────────────────────

@dataclass(slots=True)
class ImagePayload:
    """An encoded, model-ready image."""

    b64: str
    mime: str
    width: int
    height: int

    @property
    def data_url(self) -> str:
        return f"data:{self.mime};base64,{self.b64}"


def _to_pil_image(
    source: Union[Image.Image, bytes, bytearray, str, Path],
) -> Image.Image:
    """Accept a PIL image, raw bytes, or a file path."""
    if isinstance(source, Image.Image):
        return source
    if isinstance(source, (bytes, bytearray)):
        return Image.open(io.BytesIO(bytes(source)))
    if isinstance(source, (str, Path)):
        return Image.open(str(source))
    raise TypeError(f"Unsupported image source type: {type(source)!r}")


def prepare_image(
    source: Union[Image.Image, bytes, bytearray, str, Path],
    max_side: int = MAX_IMAGE_SIDE_DEFAULT,
    jpeg_quality: int = JPEG_QUALITY_DEFAULT,
) -> ImagePayload:
    """Normalise any image source into an encoded, model-friendly payload.

    * Converts to RGB (or keeps RGBA when the image has transparency)
    * Downscale (LANCZOS) when the long side exceeds ``max_side``
    * Encodes to JPEG (screenshots/text) or PNG (transparency), base64
    """
    image = _to_pil_image(source)

    if image.mode not in ("RGB", "RGBA"):
        image = image.convert("RGB")

    width, height = image.size
    long_side = max(width, height)
    if long_side > max_side:
        scale = max_side / long_side
        image = image.resize(
            (
                max(1, int(width * scale)),
                max(1, int(height * scale)),
            ),
            Image.LANCZOS,
        )

    buffer = io.BytesIO()
    if image.mode == "RGBA":
        image.save(buffer, format="PNG")
        mime = "image/png"
    else:
        image.save(buffer, format="JPEG", quality=jpeg_quality)
        mime = "image/jpeg"

    logger.debug(
        "Prepared image %dx%d (%s, %d KB base64)",
        image.width,
        image.height,
        mime,
        len(buffer.getvalue()) * 4 // 3 // 1024,
    )

    return ImagePayload(
        b64=base64.b64encode(buffer.getvalue()).decode("ascii"),
        mime=mime,
        width=image.width,
        height=image.height,
    )


# ─────────────────────────────────────────────────────────
# MULTIMODAL MESSAGE
# ─────────────────────────────────────────────────────────

def build_image_message(text: str, payload: ImagePayload) -> dict:
    """Build an OpenAI-compatible multimodal user message.

    llama.cpp's OpenAI-compatible endpoint (server started with the
    matching ``--mmproj``) accepts exactly this format for multimodal
    models: a user message whose content is a list of ``text`` and
    ``image_url`` parts.
    """
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": payload.data_url}},
        ],
    }


# ─────────────────────────────────────────────────────────
# VISION SERVICE
# ─────────────────────────────────────────────────────────

class VisionService:
    """Composes image messages and sends them through the WebAgent.

    Reusing the agent (instead of calling the client directly) means the
    model can still call web tools while looking at an image — for
    example a screenshot of a question that references something it
    should verify online.
    """

    def __init__(self, agent: WebAgent) -> None:
        self.agent = agent

    def attach_image(
        self,
        history: Iterable[dict],
        payload: ImagePayload,
        text: str | None = None,
    ) -> list[dict]:
        """Return a copy of ``history`` where the LAST user message is
        replaced by a multimodal message carrying the image.

        Used by the UI, which keeps a text-only history in memory (for
        display and future turns) and only attaches the image to the
        request the image belongs to.
        """
        messages = [dict(m) for m in history]
        for index in range(len(messages) - 1, -1, -1):
            if messages[index].get("role") == "user":
                messages[index] = build_image_message(
                    text or DEFAULT_VISION_PROMPT,
                    payload,
                )
                break
        return messages

    def build_messages(
        self,
        history: Iterable[dict] | None,
        payload: ImagePayload,
        text: str | None = None,
    ) -> list[dict]:
        """History plus a NEW multimodal user message with the image."""
        messages = [dict(m) for m in (history or [])]
        messages.append(build_image_message(text or DEFAULT_VISION_PROMPT, payload))
        return messages

    def ask(
        self,
        image: Union[Image.Image, bytes, bytearray, str, Path],
        text: str | None = None,
        history: Iterable[dict] | None = None,
        max_side: int = MAX_IMAGE_SIDE_DEFAULT,
    ) -> str:
        """One-shot: ask the model about an image, return the full reply."""
        payload = prepare_image(image, max_side=max_side)
        return self.agent.ask(self.build_messages(history, payload, text))

    def ask_stream(
        self,
        image: Union[Image.Image, bytes, bytearray, str, Path],
        text: str | None = None,
        history: Iterable[dict] | None = None,
        max_side: int = MAX_IMAGE_SIDE_DEFAULT,
    ) -> Iterator[str]:
        """Streaming version of :meth:`ask`."""
        payload = prepare_image(image, max_side=max_side)
        return self.agent.ask_stream(self.build_messages(history, payload, text))
