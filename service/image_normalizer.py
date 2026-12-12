import io
import logging
import time

from PIL import Image, ImageOps

from service.temporary_images import InvalidImage, decode_image, validate_dimensions

logger = logging.getLogger(__name__)


class ImageNormalizer:
    def normalize(self, image: bytes, width: int, height: int) -> bytes:
        validate_dimensions(width, height)
        started = time.monotonic()
        target = (width, height)
        with decode_image(image) as source:
            logger.info(
                "Image normalization started source=%dx%d target=%dx%d source_ratio=%.6f "
                "target_ratio=%.6f input_bytes=%d",
                *source.size, *target, source.width / source.height, width / height, len(image),
            )
            try:
                if source.size == target and source.getexif().get(274, 1) == 1:
                    logger.info("Image normalization skipped result=%dx%d output_bytes=%d elapsed=%.3fs",
                                *target, len(image), time.monotonic() - started)
                    return image

                oriented = ImageOps.exif_transpose(source)
                # Palette and bilevel images otherwise force nearest-neighbour sampling.
                alpha = "A" in oriented.getbands() or "transparency" in oriented.info
                mode = "RGBA" if alpha else "RGB"
                pixels = oriented if oriented.mode == mode else oriented.convert(mode)
                fitted = ImageOps.fit(pixels, target, method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
                fitted.info.clear()
                buffer = io.BytesIO()
                fitted.save(buffer, format="PNG")
            except (OSError, ValueError, SyntaxError) as exc:
                raise InvalidImage("Cannot normalize the input image") from exc
        logger.info("Image normalization completed result=%dx%d output_bytes=%d elapsed=%.3fs",
                    *target, buffer.tell(), time.monotonic() - started)
        return buffer.getvalue()
