import asyncio
import base64
from typing import BinaryIO

from starlette.concurrency import run_in_threadpool

from config.dataclasses import VideoConfig
from service.ai_clients.ai_client_protocols import VideoModelClientProtocol, VideoOutput
from service.exceptions import VideoModelError
from service.image_normalizer import ImageNormalizer
from service.image_optimizer import ImageOptimizer, OptimizedImage
from service.temporary_images import ASSET_PATH, ImageTooLarge, InvalidImage, TemporaryImageStore, decode_image
from service.video_processing import VideoProcessor


class ImageAnimationService:
    def __init__(
        self, client: VideoModelClientProtocol, store: TemporaryImageStore, config: VideoConfig
    ):
        self.client = client
        self.store = store
        self.config = config
        self.video_processor = VideoProcessor(config)
        self.normalizer = ImageNormalizer()
        self.optimizer = ImageOptimizer(config.image_optimizer)

    def _read(self, image: BinaryIO) -> bytes:
        data = image.read(self.store.max_bytes + 1)
        if len(data) > self.store.max_bytes:
            raise ImageTooLarge("Image exceeds the configured byte limit")
        decode_image(data).close()
        return data

    def _prepare(self, data: bytes, output: VideoOutput) -> OptimizedImage:
        normalized = self.normalizer.normalize(data, output.width, output.height)
        result = self.optimizer.optimize(normalized)
        with decode_image(result.data) as final:
            if final.size != (output.width, output.height):
                raise InvalidImage("Optimized frame does not match requested video dimensions")
        return result

    async def animate(self, image: BinaryIO, prompt: str, output: VideoOutput) -> str:
        data = await run_in_threadpool(self._read, image)
        deadline = asyncio.get_running_loop().time() + self.config.timeout_seconds
        try:
            async with asyncio.timeout_at(deadline):
                await self.client.validate_output(output)
            result = await run_in_threadpool(self._prepare, data, output)
            token = await run_in_threadpool(self.store.save_bytes, result.data, result.extension)
            try:
                url = f"{self.config.public_base_url.rstrip('/')}{ASSET_PATH}/{token}"
                async with asyncio.timeout_at(deadline):
                    video = await self.client.generate(url, prompt, output)
            finally:
                self.store.remove(token)
        except TimeoutError as exc:
            raise VideoModelError("Video generation timed out", status_code=504) from exc
        video = await run_in_threadpool(self.video_processor.process, video, output)
        return await run_in_threadpool(lambda: base64.b64encode(video).decode("ascii"))
