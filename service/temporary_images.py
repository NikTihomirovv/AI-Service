import io
import os
import re
import secrets
import time
from pathlib import Path
from typing import BinaryIO

from PIL import Image, UnidentifiedImageError


ASSET_PATH = "/api/v1/assets/temporary"
TOKEN_PATTERN = re.compile(r"[a-f0-9]{64}(?:[.](?:jpg|png|webp))?")
IMAGE_TYPES = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}


class InvalidImage(ValueError):
    pass


class ImageTooLarge(InvalidImage):
    pass


def validate_dimensions(width: int, height: int) -> None:
    if (type(width) is not int or type(height) is not int
            or min(width, height) < 300 or width * height > 25_000_000):
        raise InvalidImage("Expected dimensions of at least 300x300 and at most 25 megapixels")


def decode_image(data: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(data), formats=list(IMAGE_TYPES)) as image:
            validate_dimensions(*image.size)
            if getattr(image, "n_frames", 1) != 1:
                raise InvalidImage("Expected a still image")
            image.verify()
        with Image.open(io.BytesIO(data), formats=list(IMAGE_TYPES)) as image:
            image.load()
            return image
    except InvalidImage:
        raise
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise InvalidImage("Expected a valid JPEG, PNG or WebP image") from exc


class TemporaryImageStore:
    def __init__(self, directory: str, ttl: int, max_bytes: int):
        self.directory = Path(directory)
        self.ttl = ttl
        self.max_bytes = max_bytes

    def save(self, source: BinaryIO) -> str:
        data = source.read(self.max_bytes + 1)
        if len(data) > self.max_bytes:
            raise ImageTooLarge("Image exceeds the configured byte limit")
        decode_image(data).close()
        return self.save_bytes(data, "")

    def save_bytes(self, data: bytes, extension: str) -> str:
        if len(data) > self.max_bytes:
            raise ImageTooLarge("Image exceeds the configured byte limit")
        if extension not in ("", ".jpg", ".png", ".webp"):
            raise InvalidImage("Unsupported image extension")
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        token = secrets.token_hex(32) + extension
        path = self.directory / token
        staging = path.with_suffix(".part")
        file = staging.open("xb")
        try:
            with file:
                file.write(data)
            expiry = time.time() + self.ttl
            os.utime(staging, (expiry, expiry))
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)
        return token

    def read(self, token: str) -> tuple[bytes, str] | None:
        if not TOKEN_PATTERN.fullmatch(token):
            return None
        try:
            with (self.directory / token).open("rb") as file:
                if os.fstat(file.fileno()).st_mtime <= time.time():
                    return None
                data = file.read(self.max_bytes + 1)
                if len(data) > self.max_bytes:
                    return None
            with Image.open(io.BytesIO(data), formats=list(IMAGE_TYPES)) as image:
                return data, IMAGE_TYPES[image.format]
        except (FileNotFoundError, UnidentifiedImageError):
            return None

    def remove(self, token: str) -> None:
        if TOKEN_PATTERN.fullmatch(token):
            (self.directory / token).unlink(missing_ok=True)

    def cleanup(self) -> None:
        if not self.directory.is_dir():
            return
        now = time.time()
        for path in self.directory.iterdir():
            if not TOKEN_PATTERN.fullmatch(path.name.removesuffix(".part")):
                continue
            try:
                expiry = path.stat().st_mtime
                if path.suffix == ".part":
                    expiry += self.ttl
                if expiry <= now:
                    path.unlink(missing_ok=True)
            except FileNotFoundError:
                continue
