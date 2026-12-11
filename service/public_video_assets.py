import asyncio

import httpx
from starlette.concurrency import run_in_threadpool

from service.exceptions import VideoModelError
from service.temporary_images import TemporaryImageStore


class PublicVideoAssets:
    def __init__(self, client: httpx.AsyncClient, store: TemporaryImageStore):
        self.client = client
        self.store = store

    async def verify(self, image_url: str) -> None:
        asset = await run_in_threadpool(self.store.read, image_url.rsplit("/", 1)[-1])
        if asset is None:
            raise VideoModelError("Temporary video image is no longer available", status_code=503)
        expected, content_type = asset
        try:
            async with asyncio.timeout(8):
                for attempt in range(2):
                    try:
                        if await self._matches(image_url, expected, content_type):
                            return
                        break
                    except httpx.HTTPError:
                        if attempt == 0:
                            await asyncio.sleep(0.25)
        except TimeoutError:
            pass
        raise VideoModelError("Video tunnel could not deliver the temporary image", status_code=503)

    async def _matches(self, image_url: str, expected: bytes, content_type: str) -> bool:
        async with self.client.stream("GET", image_url, timeout=3.5) as response:
            if response.status_code == 429 or response.status_code >= 500:
                response.raise_for_status()
            actual_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if response.status_code != 200 or actual_type != content_type:
                return False
            offset = 0
            async for chunk in response.aiter_bytes(chunk_size=65536):
                end = offset + len(chunk)
                if chunk != expected[offset:end]:
                    return False
                offset = end
            return offset == len(expected)
