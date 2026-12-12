import asyncio
import logging
import time
from urllib.parse import urlsplit

import httpx
from starlette.concurrency import run_in_threadpool

from config.loader import read_tunnel_address
from service.exceptions import VideoModelError
from service.temporary_images import ASSET_PATH, TemporaryImageStore


logger = logging.getLogger(__name__)
RECOVERY_SECONDS = 25
VERIFY_SECONDS = 180
MAX_ATTEMPTS = 4


def valid_origin(value: str) -> bool:
    try:
        url = urlsplit(value)
        url.port
        return bool(
            url.scheme == "https" and url.hostname and url.username is None
            and url.password is None and url.path in ("", "/")
            and not any(c.isspace() or ord(c) < 32 or c in "?#\\" for c in value)
            and httpx.URL(value).host
        )
    except (ValueError, httpx.InvalidURL):
        return False


async def wait_for_origin(address_file: str) -> str:
    try:
        async with asyncio.timeout(RECOVERY_SECONDS):
            while True:
                origin = read_tunnel_address(address_file)
                if valid_origin(origin):
                    return origin.rstrip("/")
                await asyncio.sleep(0.5)
    except TimeoutError:
        logger.warning("Tunnel state missing, expired or invalid for %ss", RECOVERY_SECONDS)
        raise VideoModelError(
            "Video tunnel unavailable. Start the managed tunnel or set VIDEO_PUBLIC_BASE_URL",
            status_code=503,
        ) from None


class PublicVideoAssets:
    def __init__(self, client: httpx.AsyncClient, store: TemporaryImageStore,
                 address_file: str | None = None):
        self.client = client
        self.store = store
        self.address_file = address_file

    async def verify(self, image_url: str) -> str:
        token = image_url.rsplit("/", 1)[-1]
        asset = await run_in_threadpool(self.store.read, token)
        if asset is None:
            raise VideoModelError("Temporary video image is no longer available", status_code=503)
        expected, content_type = asset
        started = time.monotonic()
        try:
            async with asyncio.timeout(VERIFY_SECONDS):
                for attempt in range(1, MAX_ATTEMPTS + 1):
                    if self.address_file:
                        origin = await wait_for_origin(self.address_file)
                        image_url = f"{origin}{ASSET_PATH}/{token}"
                    try:
                        transfer_started = time.monotonic()
                        reason = await self._probe(image_url, expected, content_type)
                    except httpx.HTTPError as exc:
                        reason = type(exc).__name__
                    elapsed = time.monotonic() - started
                    if reason is None:
                        logger.info("Public image verified attempt=%d bytes=%d transfer=%.3fs elapsed=%.2fs",
                                    attempt, len(expected), time.monotonic() - transfer_started, elapsed)
                        return image_url
                    logger.warning("Public image probe failed attempt=%d reason=%s bytes_expected=%d "
                                   "elapsed=%.2fs", attempt, reason, len(expected), elapsed)
                    if reason in ("content mismatch", "MIME mismatch", "redirect"):
                        break
                    if attempt < MAX_ATTEMPTS:
                        await asyncio.sleep(2 ** (attempt - 1))
        except TimeoutError:
            logger.warning("Public image verification deadline exceeded (%ss), bytes_expected=%d",
                           VERIFY_SECONDS, len(expected))
        raise VideoModelError("Video tunnel could not deliver the temporary image", status_code=503)

    async def _probe(self, image_url: str, expected: bytes, content_type: str) -> str | None:
        if not self.address_file:
            return await self._check(image_url, expected, content_type)
        # A slow download can outlive its domain. Check again even on a successful GET.
        origin = image_url.split(ASSET_PATH + "/", 1)[0]
        task = asyncio.create_task(self._check(image_url, expected, content_type))
        try:
            while True:
                await asyncio.wait({task}, timeout=1)
                current = read_tunnel_address(self.address_file).rstrip("/")
                if current != origin:
                    return "origin changed during GET"
                if task.done():
                    return task.result()
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            elif not task.cancelled():
                task.exception()

    async def _check(self, image_url: str, expected: bytes, content_type: str) -> str | None:
        async with self.client.stream("GET", image_url, timeout=httpx.Timeout(30, connect=8),
                                      follow_redirects=False) as response:
            if response.is_redirect:
                return "redirect"
            if response.status_code != 200:
                return f"HTTP {response.status_code}"
            actual_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if actual_type != content_type:
                return "MIME mismatch"
            offset = 0
            async for chunk in response.aiter_bytes(chunk_size=65536):
                end = offset + len(chunk)
                if chunk != expected[offset:end]:
                    return "content mismatch"
                offset = end
            return None if offset == len(expected) else "truncated"
