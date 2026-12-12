import io
import logging
import time
from dataclasses import dataclass

from PIL import Image, ImageOps

from config.dataclasses import ImageOptimizerConfig
from service.temporary_images import IMAGE_TYPES, ImageTooLarge, InvalidImage, decode_image

logger = logging.getLogger(__name__)
EXTENSIONS = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}


@dataclass(frozen=True)
class OptimizedImage:
    data: bytes
    mime_type: str
    extension: str
    quality: int | None


class ImageOptimizer:
    def __init__(self, config: ImageOptimizerConfig = ImageOptimizerConfig()):
        self.config = config

    def optimize(self, data: bytes) -> OptimizedImage:
        started = time.monotonic()
        with decode_image(data) as image:
            original = image.format
            fmt, encoded, quality = original, data, None
            if self.config.enabled and len(data) > self.config.target_size_kb * 1024:
                try:
                    candidate, q = self._encode(image)
                except (ValueError, OSError, SyntaxError) as exc:
                    raise InvalidImage("Cannot encode this image as WebP at its original resolution") from exc
                if len(candidate) < len(data):
                    fmt, encoded, quality = "WEBP", candidate, q
            logger.info(
                "Image optimization source=%s width=%d height=%d input_bytes=%d output=%s "
                "output_bytes=%d ratio=%.2f quality=%s elapsed=%.3fs",
                original, *image.size, len(data), fmt, len(encoded), len(data) / len(encoded),
                quality or "unchanged", time.monotonic() - started,
            )
        if self.config.enabled and len(encoded) > self.config.max_size_kb * 1024:
            raise ImageTooLarge(
                f"Cannot fit image within {self.config.max_size_kb} KiB at original resolution "
                f"with minimum quality {self.config.min_quality}"
            )
        return OptimizedImage(encoded, IMAGE_TYPES[fmt], EXTENSIONS[fmt], quality)

    def _encode(self, image: Image.Image) -> tuple[bytes, int]:
        cfg = self.config
        oriented = ImageOps.exif_transpose(image)
        alpha = "A" in oriented.getbands() or "transparency" in oriented.info
        mode = "RGBA" if alpha else "RGB"
        pixels = oriented if oriented.mode == mode else oriented.convert(mode)
        quality = cfg.initial_quality
        while True:
            buffer = io.BytesIO()
            pixels.save(buffer, "WEBP", quality=quality)
            if buffer.tell() <= cfg.target_size_kb * 1024 or quality == cfg.min_quality:
                return buffer.getvalue(), quality
            quality = max(cfg.min_quality, quality - cfg.quality_step)
