import asyncio
import logging
import math
import re
import time
from contextlib import contextmanager
from collections.abc import Awaitable, Callable
from fractions import Fraction

import httpx

from config.dataclasses import VideoConfig
from service.ai_clients.ai_client_protocols import VideoOutput
from service.exceptions import VideoModelError

logger = logging.getLogger(__name__)


# Provider text can include signed input URLs. Only expose documented codes and local descriptions.
VIDEO_ERRORS = {
    "VIDEO_INPUT_UNAVAILABLE": "Provod could not retrieve an input asset. Check URL availability and expiry.",
    "VIDEO_UPSTREAM_INVALID_REQUEST": "The video provider rejected the generation parameters.",
    "VIDEO_CONTENT_REJECTED": "The video provider rejected the content.",
    "VIDEO_COPYRIGHT_RESTRICTED": "The video provider reported a copyright restriction.",
    "VIDEO_UPSTREAM_RATE_LIMITED": "The video provider rate limit was reached.",
    "VIDEO_UPSTREAM_UNAVAILABLE": "The video provider was unavailable.",
    "VIDEO_UPSTREAM_TIMEOUT": "The video provider timed out.",
    "VIDEO_UPSTREAM_INVALID_RESPONSE": "The video provider returned an invalid response.",
    "VIDEO_ARTIFACT_STORAGE_FAILED": "Provod could not store the generated video.",
    "VIDEO_GENERATION_FAILED": "The video provider could not complete generation.",
}


def video_failure(job: dict) -> str:
    error = job.get("error")
    code = job.get("error_code") or (error.get("code") if isinstance(error, dict) else None)
    if isinstance(code, str) and code in VIDEO_ERRORS:
        return f"{code}: {VIDEO_ERRORS[code]}"
    return "No recognized error code. Check the job ID with Provod support."


def _payment_error(response: httpx.Response) -> VideoModelError:
    # Never echo arbitrary provider messages, identifiers, URLs or response headers.
    safe = {}
    try:
        body = response.json()
    except (ValueError, RecursionError, httpx.ResponseNotRead):
        body = None
    if isinstance(body, dict):
        for obj in (body, body.get("error")):
            if not isinstance(obj, dict):
                continue
            for name in ("code", "error_code", "type", "error", "message"):
                value = obj.get(name)
                if isinstance(value, str) and value.upper() in (
                    "API_KEY_SPEND_LIMIT_EXCEEDED", "INSUFFICIENT_BALANCE", "INSUFFICIENT_FUNDS",
                    "INSUFFICIENT_CREDITS", "INSUFFICIENT BALANCE", "PAYMENT_REQUIRED",
                    "BILLING_ERROR", "FIRST_TOP_UP_REQUIRED", "INSUFFICIENT_QUOTA",
                ):
                    safe[name] = value.upper()
            for name in ("availableBalance", "reservedBalance", "requiredBalance", "balance",
                         "required", "available", "limit", "spent", "reserved", "estimatedCost"):
                value = obj.get(name)
                if type(value) in (float, int) and abs(value) < 1e12 and math.isfinite(value):
                    safe[name] = value
            if obj.get("currency") in ("RUB", "USD"):
                safe["currency"] = obj["currency"]
            if obj.get("period") in ("DAY", "WEEK", "MONTH", "day", "week", "month"):
                safe["period"] = obj["period"]
            reset = obj.get("resetAt")
            if isinstance(reset, str) and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?Z", reset):
                safe["resetAt"] = reset
    logger.warning("Provod AI HTTP 402 method=%s billing=%s", response.request.method, safe or "unclassified")
    if "API_KEY_SPEND_LIMIT_EXCEEDED" in safe.values():
        detail = "Provod AI API key spending limit exceeded. Check the limit and its reset time."
    else:
        detail = ("Provod AI payment required. Check available balance, active reservations "
                  "and API key spending limits.")
    return VideoModelError(detail, status_code=402)


@contextmanager
def _translate_http_errors():
    try:
        yield
    except httpx.TimeoutException as exc:
        raise VideoModelError("Provod AI video request timed out", status_code=504) from exc
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 402:
            raise _payment_error(exc.response) from None
        raise VideoModelError(f"Provod AI returned HTTP {exc.response.status_code}") from exc
    except httpx.HTTPError as exc:
        raise VideoModelError(f"Could not communicate with Provod AI ({type(exc).__name__})") from exc


class ProvodVideoClient:
    RESOLUTIONS = {480: "480p", 720: "720p", 1080: "1080p", 2160: "4K"}
    ROUNDED_RATIOS = {(854, 480): "16:9", (480, 854): "9:16"}
    RATIO_NAMES = {Fraction(7, 3): "21:9", Fraction(3, 7): "9:21"}

    def __init__(
        self, client: httpx.AsyncClient, config: VideoConfig, *,
        verify_image: Callable[[str], Awaitable[str]],
    ):
        self.client = client
        self.config = config
        self.verify_image = verify_image

        # The DI container creates one client per animation request.
        self._validated: tuple[VideoOutput, str, str, bool] | None = None

    async def validate_output(self, output: VideoOutput) -> None:
        with _translate_http_errors():
            catalog = self._json(await self.client.get("videos/models"))
            models = catalog.get("data")
            if not isinstance(models, list):
                raise VideoModelError("Invalid Provod AI video model catalog")
            model = next((entry for entry in models if isinstance(entry, dict)
                          and entry.get("id") == self.config.model), None)
            if model is None or model.get("available") is not True:
                raise VideoModelError("Configured video model is unavailable in Provod AI")

            resolution, ratio = self._output_parameters(model, output)
            self._validated = (output, resolution, ratio, model.get("generate_audio") is True)

    async def generate(self, image_url: str, prompt: str, output: VideoOutput) -> bytes:
        if self._validated is None or self._validated[0] != output:
            await self.validate_output(output)
        assert self._validated is not None
        _, resolution, aspect_ratio, supports_audio_control = self._validated
        self._validated = None
        with _translate_http_errors():
            verified_url = await self.verify_image(image_url)
            payload = {
                "model": self.config.model,
                "prompt": prompt,
                "duration": output.duration,
                "resolution": resolution,
                "aspect_ratio": aspect_ratio,
                "frame_images": [{
                    "type": "image_url",
                    "frame_type": "first_frame",
                    "image_url": {"url": verified_url},
                }],
            }
            if supports_audio_control:
                payload["generate_audio"] = output.generate_audio
            logger.info(
                "Provod AI video model=%s resolution=%s aspect_ratio=%s duration=%ds generate_audio=%s",
                self.config.model, resolution, aspect_ratio, output.duration,
                payload.get("generate_audio", "omitted"),
            )
            # A lost response can still mean a billed job. Never replay this POST.
            created = self._json(await self.client.post("videos", json=payload, follow_redirects=False))
            job_id = created.get("id")
            if not isinstance(job_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", job_id):
                raise VideoModelError("Invalid Provod AI video job ID")

            return await self._wait_for_video(job_id, created)

    async def _wait_for_video(self, job_id: str, job: dict) -> bytes:
        started = time.monotonic()
        logger.info("Provod video job created id=%s", job_id)
        previous = None
        try:
            while True:
                status = job.get("status")
                if status not in ("pending", "in_progress", "completed", "failed", "cancelled", "expired"):
                    raise VideoModelError(f"Unrecognized Provod AI video job status (id={job_id})")
                if status != previous:
                    logger.info("Provod video id=%s status=%s waited=%.3fs",
                                job_id, status, time.monotonic() - started)
                    previous = status
                if status == "completed":
                    break
                if status in ("failed", "cancelled", "expired"):
                    raise VideoModelError(f"Provod AI video job {status} (id={job_id}). {video_failure(job)}")
                await asyncio.sleep(self.config.poll_interval_seconds)
                job = self._json(await self.client.get(f"videos/{job_id}"))
        finally:
            logger.info("Provod video polling ended id=%s waited=%.3fs", job_id, time.monotonic() - started)
        return await self.download(job_id)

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

        if output.generate_audio and model.get("generate_audio") is not True:
            raise VideoModelError("Configured video model does not support audio generation control",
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

    async def download(self, job_id: str) -> bytes:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", job_id):
            raise VideoModelError("Invalid Provod AI video job ID")
        job_path = f"videos/{job_id}"
        started = time.monotonic()
        logger.info("Provod video download started id=%s", job_id)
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
        logger.info("Provod video download completed id=%s bytes=%d elapsed=%.3fs",
                    job_id, len(data), time.monotonic() - started)
        return bytes(data)
