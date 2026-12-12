"""Read an existing Provod job and recover its original MP4 without creating a job."""
import argparse
import asyncio
import io
import os
import re
from pathlib import Path

import av
import httpx

from config.loader import load_config
from service.ai_clients.provod_video_client import ProvodVideoClient, video_failure
from service.exceptions import VideoModelError


async def no_submission(url: str) -> str:
    raise RuntimeError("Submission disabled")


def inspect_video(data: bytes):
    if data[4:8] != b"ftyp":
        raise ValueError("Expected MP4")
    with av.open(io.BytesIO(data), format="mov", options={"err_detect": "explode"}) as container:
        stream = container.streams.video[0]
        frames = 0
        for frame in container.decode(stream):
            if frame.is_corrupt:
                raise ValueError("Corrupt frame")
            frames += 1
        if not frames or (stream.frames and frames != stream.frames):
            raise ValueError("Incomplete video")
        duration = float(stream.duration * stream.time_base) if stream.duration else container.duration / av.time_base
        print(f"{stream.width}x{stream.height} duration={duration:.3f}s fps={float(stream.average_rate or frames / duration):g} "
              f"frames={frames} audio_tracks={len(container.streams.audio)} bytes={len(data)}")


async def recover(client: httpx.AsyncClient, job_id: str, dest: Path):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", job_id):
        raise ValueError("Invalid job ID")
    response = await client.get(f"videos/{job_id}")
    job = response.raise_for_status().json()
    if job.get("id", job_id) != job_id:
        raise ValueError("Unexpected job ID")
    status = job.get("status")
    if status not in ("pending", "in_progress", "completed", "failed", "cancelled", "expired"):
        raise ValueError("Unexpected job status")
    print(f"id={job_id} status={status}")
    if status in ("failed", "cancelled", "expired"):
        print(video_failure(job))
    usage = job.get("usage")
    if isinstance(usage, dict) and type(usage.get("cost")) in (float, int):
        print("usage.cost (USD)", usage["cost"])
    generation = job.get("generation_id") or response.headers.get("x-generation-id")
    if isinstance(generation, str) and re.fullmatch(r"gen-[0-9A-Za-z-]{1,124}", generation):
        try:
            result = await client.get("generation", params={"id": generation})
            billing = result.raise_for_status().json()["data"]
            if billing.get("currency") in ("RUB", "USD") and type(billing.get("total_cost")) in (int, float):
                print("total_cost", billing["total_cost"], billing["currency"])
            else:
                print("No confirmed charge")
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
            print("Billing unavailable", type(exc).__name__)
    else:
        print("No billing generation ID")
    if status == "completed":
        video = await ProvodVideoClient(client, load_config().video, verify_image=no_submission).download(job_id)
        inspect_video(video)
        with dest.open("xb") as file:
            file.write(video)
        print("Saved original MP4")


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_id")
    args = parser.parse_args()
    key = os.environ.get("PROVOD_API_KEY", "").strip()
    if not key:
        raise SystemExit("Set PROVOD_API_KEY in the environment")
    async with httpx.AsyncClient(base_url="https://api.provod.ai/v1/", timeout=30,
                                 headers={"Authorization": f"Bearer {key}"}) as client:
        await recover(client, args.job_id, Path("recovered_animation.mp4"))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except httpx.HTTPStatusError as exc:
        raise SystemExit(f"Provod HTTP {exc.response.status_code}") from None
    except (httpx.HTTPError, ValueError, OSError, IndexError, VideoModelError) as exc:
        raise SystemExit(f"Recovery failed: {type(exc).__name__}") from None
