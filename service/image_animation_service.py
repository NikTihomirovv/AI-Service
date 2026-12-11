import asyncio
import base64
from typing import BinaryIO

from starlette.concurrency import run_in_threadpool

from config.dataclasses import VideoConfig
from service.ai_clients.ai_client_protocols import VideoModelClientProtocol, VideoOutput
from service.exceptions import VideoModelError
from service.temporary_images import ASSET_PATH, TemporaryImageStore
from service.video_processing import VideoProcessor


class ImageAnimationService:
    def __init__(
        self, client: VideoModelClientProtocol, store: TemporaryImageStore, config: VideoConfig
    ):
        self.client = client
        self.store = store
        self.config = config
        self.video_processor = VideoProcessor(config)

    async def animate(self, image: BinaryIO, prompt: str, output: VideoOutput) -> str:
        token = await run_in_threadpool(self.store.save, image)
        try:
            url = f"{self.config.public_base_url.rstrip('/')}{ASSET_PATH}/{token}"
            async with asyncio.timeout(self.config.timeout_seconds):
                video = await self.client.generate(url, prompt, output)
        except TimeoutError as exc:
            raise VideoModelError("Video generation timed out", status_code=504) from exc
        finally:
            self.store.remove(token)
        video = await run_in_threadpool(self.video_processor.process, video, output)
        return await run_in_threadpool(lambda: base64.b64encode(video).decode("ascii"))
