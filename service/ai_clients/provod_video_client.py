import asyncio
import re
from collections.abc import Awaitable, Callable
from fractions import Fraction

import httpx

from config.dataclasses import VideoConfig
from service.ai_clients.ai_client_protocols import VideoOutput
from service.exceptions import VideoModelError


class ProvodVideoClient:
    RESOLUTIONS = {480: "480p", 720: "720p", 1080: "1080p", 2160: "4K"}
    ROUNDED_RATIOS = {(854, 480): "16:9", (480, 854): "9:16"}
    RATIO_NAMES = {Fraction(7, 3): "21:9", Fraction(3, 7): "9:21"}

    def __init__(
        self, client: httpx.AsyncClient, config: VideoConfig, *,
        verify_image: Callable[[str], Awaitable[None]],
    ):
        self.client = client
        self.config = config
        self.verify_image = verify_image

    async def generate(self, image_url: str, prompt: str, output: VideoOutput) -> bytes:
        try:
            catalog = self._json(await self.client.get("videos/models"))
            models = catalog.get("data")
            if not isinstance(models, list):
                raise VideoModelError("Invalid Provod AI video model catalog")
            model = next((entry for entry in models if isinstance(entry, dict)
                          and entry.get("id") == self.config.model), None)
            if model is None or model.get("available") is not True:
                raise VideoModelError("Configured video model is unavailable in Provod AI")

            resolution, aspect_ratio = self._output_parameters(model, output)
            supports_audio_control = model.get("generate_audio") is True
            if output.generate_audio and not supports_audio_control:
                raise VideoModelError("Configured video model does not support audio generation control",
                                      status_code=422)
            payload = {
                "model": self.config.model,
                "prompt": prompt,
                "duration": output.duration,
                "resolution": resolution,
                "aspect_ratio": aspect_ratio,
                "frame_images": [{
                    "type": "image_url",
                    "frame_type": "first_frame",
                    "image_url": {"url": image_url},
                }],
            }
            if supports_audio_control:
                payload["generate_audio"] = output.generate_audio
            await self.verify_image(image_url)
            created = self._json(await self.client.post("videos", json=payload))
            job_id = created.get("id")
            if not isinstance(job_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", job_id):
                raise VideoModelError("Invalid Provod AI video job ID")

            job_path = f"videos/{job_id}"
            status = created.get("status")
            while status in ("pending", "in_progress"):
                await asyncio.sleep(self.config.poll_interval_seconds)
                status = self._json(await self.client.get(job_path)).get("status")
            if status in ("failed", "cancelled", "expired"):
                raise VideoModelError(f"Provod AI video job {status}")
            if status != "completed":
                raise VideoModelError("Unrecognized Provod AI video job status")

            return await self._download(job_path)
        except httpx.TimeoutException as exc:
            raise VideoModelError("Provod AI video request timed out", status_code=504) from exc
        except httpx.HTTPStatusError as exc:
            raise VideoModelError(f"Provod AI returned HTTP {exc.response.status_code}") from exc
        except httpx.HTTPError as exc:
            raise VideoModelError("Could not communicate with Provod AI") from exc

    def _output_parameters(self, model: dict, output: VideoOutput) -> tuple[str, str]:
        fields = ("supported_sizes", "supported_durations", "supported_resolutions",
                  "supported_aspect_ratios", "supported_frame_images")
        if any(not isinstance(model.get(field), list) for field in fields):
            raise VideoModelError("Provod AI catalog did not provide the video model's capabilities")
        if "first_frame" not in model["supported_frame_images"]:
            raise VideoModelError("Configured video model does not support a first frame", status_code=422)
        size = f"{output.width}x{output.height}"
        if size not in model["supported_sizes"]:
            allowed = ", ".join(map(str, model["supported_sizes"]))
            raise VideoModelError(f"Unsupported video size {size}. Supported sizes: {allowed}", status_code=422)
        if output.duration not in model["supported_durations"]:
            allowed = ", ".join(map(str, model["supported_durations"]))
            raise VideoModelError(f"Unsupported video duration {output.duration}s. Supported seconds: {allowed}",
                                  status_code=422)

        ratio = Fraction(output.width, output.height)
        aspect_ratio = self.ROUNDED_RATIOS.get(
            (output.width, output.height),
            self.RATIO_NAMES.get(ratio, f"{ratio.numerator}:{ratio.denominator}"),
        )
        resolution = self.RESOLUTIONS.get(min(output.width, output.height))
        if (resolution is None or resolution not in model["supported_resolutions"]
                or aspect_ratio not in model["supported_aspect_ratios"]):
            raise VideoModelError(f"Unsupported resolution or aspect ratio for video size {size}", status_code=422)
        return resolution, aspect_ratio

    @staticmethod
    def _json(response: httpx.Response) -> dict:
        response.raise_for_status()
        try:
            data = response.json()
        except ValueError as exc:
            raise VideoModelError("Invalid Provod AI video response") from exc
        if not isinstance(data, dict):
            raise VideoModelError("Invalid Provod AI video response")
        return data

    async def _download(self, job_path: str) -> bytes:
        limit = self.config.max_video_bytes
        async with self.client.stream("GET", f"{job_path}/content", params={"index": 0}) as response:
            response.raise_for_status()
            content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if content_type not in {"video/mp4", "video/webm", "video/quicktime", "application/octet-stream"}:
                raise VideoModelError("Provod AI returned an unexpected video Content-Type")
            declared_size = response.headers.get("content-length", "")
            if declared_size.isdecimal() and int(declared_size) > limit:
                raise VideoModelError("Video exceeds the configured byte limit")
            data = bytearray()
            async for chunk in response.aiter_bytes(chunk_size=65536):
                if len(data) + len(chunk) > limit:
                    raise VideoModelError("Video exceeds the configured byte limit")
                data.extend(chunk)
        return bytes(data)
