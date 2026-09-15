"""Vision pipeline: turn screenshots/images into multimodal LLM messages."""

from .vision import (
    ImagePayload,
    VisionService,
    prepare_image,
    build_image_message,
    DEFAULT_VISION_PROMPT,
    MAX_IMAGE_SIDE_DEFAULT,
)
from .bridge import ScreenshotWatcherBridge

__all__ = [
    "ImagePayload",
    "VisionService",
    "prepare_image",
    "build_image_message",
    "DEFAULT_VISION_PROMPT",
    "MAX_IMAGE_SIDE_DEFAULT",
    "ScreenshotWatcherBridge",
]
