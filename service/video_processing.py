import io
import logging
import math
import time
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import av

from config.dataclasses import VideoConfig
from service.ai_clients.ai_client_protocols import VideoOutput
from service.exceptions import VideoModelError


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VideoInfo:
    format: str
    stream_index: int
    size: tuple[int, int]
    display_ratio: Fraction
    duration: float
    fps: float
    frames: int
    audio_tracks: int


class VideoProcessor:
    def __init__(self, config: VideoConfig):
        self.config = config

    def process(self, video: bytes, output: VideoOutput) -> bytes:
        source = self._inspect(video, output)
        if output.generate_audio and not source.audio_tracks:
            raise VideoModelError("Provod AI returned no audio track for generate_audio=true")
        resize = source.size != (output.width, output.height)
        if not resize and (output.generate_audio or not source.audio_tracks):
            logger.info("FFmpeg skipped: video already matches output")
            return video

        started = time.monotonic()
        logger.info("FFmpeg started resize=%s input_bytes=%d", resize, len(video))
        processed = self._convert(video, source, output, resize)
        logger.info("FFmpeg completed output_bytes=%d elapsed=%.3fs", len(processed), time.monotonic() - started)
        result = self._inspect(processed, output)
        expected_audio_tracks = source.audio_tracks if output.generate_audio else 0
        if result.size != (output.width, output.height) or result.audio_tracks != expected_audio_tracks:
            raise VideoModelError("Processed video has incorrect dimensions or audio tracks")
        if (result.frames != source.frames
                or not math.isclose(result.fps, source.fps, rel_tol=0.001)
                or abs(result.duration - source.duration) > self._duration_tolerance(source.fps)):
            raise VideoModelError("Video processing changed the frame count, frame rate or duration")
        return processed

    def _inspect(self, video: bytes, output: VideoOutput) -> VideoInfo:
        if len(video) > self.config.max_video_bytes:
            raise VideoModelError("Video exceeds the configured byte limit")
        if video[4:8] == b"ftyp":
            input_format = "mov"
            output_format = "mov" if video[8:12] == b"qt  " else "mp4"
        elif video.startswith(b"\x1a\x45\xdf\xa3"):
            input_format = "matroska"
            output_format = "webm" if b"webm" in video[:64] else "matroska"
        else:
            raise VideoModelError("Provod AI returned an invalid video container")

        try:
            with av.open(io.BytesIO(video), format=input_format, options={"err_detect": "explode"}) as container:
                stream = container.streams.best("video")
                if stream is None or min(stream.width, stream.height) <= 0:
                    raise VideoModelError("Video does not contain a valid video stream")
                width, height = stream.width, stream.height
                ratio = Fraction(width, height) * (stream.sample_aspect_ratio or 1)
                self._check_geometry(width, height, ratio, output)
                fps = float(stream.average_rate or stream.base_rate or 0)
                if stream.duration is not None and stream.time_base is not None:
                    duration = float(stream.duration * stream.time_base)
                else:
                    duration = (container.duration or 0) / av.time_base
                if fps <= 0 or duration <= 0 or abs(duration - output.duration) > self._duration_tolerance(fps):
                    raise VideoModelError(
                        f"Video has invalid timing ({duration:.3f}s at {fps:g} FPS), expected {output.duration}s"
                    )

                frames = 0
                stream.codec_context.options = {"err_detect": "explode"}
                for frame in container.decode(stream):
                    if frame.is_corrupt or (frame.width, frame.height) != (width, height):
                        raise VideoModelError("Video contains corrupt frames or changes dimensions during playback")
                    frames += 1
                if not frames or (stream.frames and frames != stream.frames):
                    raise VideoModelError("Video is incomplete or does not contain decodable frames")
                return VideoInfo(output_format, stream.index, (width, height), ratio, duration,
                                 fps, frames, len(container.streams.audio))
        except (av.error.FFmpegError, ValueError) as exc:
            raise VideoModelError("Video could not be decoded") from exc

    def _check_geometry(self, width: int, height: int, ratio: Fraction, output: VideoOutput) -> None:
        dimension_deviation = max(abs(width / output.width - 1), abs(height / output.height - 1))
        ratio_deviation = abs(ratio / Fraction(output.width, output.height) - 1)
        if (dimension_deviation > self.config.max_source_dimension_deviation
                or ratio_deviation > self.config.max_source_aspect_ratio_deviation):
            raise VideoModelError(
                f"Video dimensions {width}x{height} or its aspect ratio differ too much "
                f"from expected {output.width}x{output.height}"
            )

    def _duration_tolerance(self, fps: float) -> float:
        return 1 / fps + self.config.duration_container_tolerance_seconds

    def _convert(self, video: bytes, source: VideoInfo, output: VideoOutput, resize: bool) -> bytes:
        with TemporaryDirectory(prefix="ai-service-video-") as directory:
            input_path = Path(directory) / "source"
            output_path = Path(directory) / f"normalized.{source.format}"
            input_path.write_bytes(video)
            command = [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-xerror",
                "-protocol_whitelist", "file", "-noautorotate", "-i", str(input_path),
                "-map", f"0:{source.stream_index}",
            ]
            if output.generate_audio:
                command.extend(["-map", "0:a", "-c:a", "copy"])
            else:
                command.append("-an")
            if resize:
                # Cover the output rectangle, rounding to the nearest even pixel
                # for chroma subsampling before taking the exact centered crop.
                width = max(output.width, 2 * round(output.height * source.display_ratio / 2))
                height = max(output.height, 2 * round(output.width / source.display_ratio / 2))
                filters = (f"scale={width}:{height}:flags=lanczos,setsar=1,"
                           f"crop={output.width}:{output.height}:(iw-ow)/2:(ih-oh)/2:exact=1")
                command.extend(["-filter_threads", "1", "-vf", filters, "-fps_mode", "passthrough"])
                if source.format == "webm":
                    command.extend(["-c:v", "libvpx-vp9", "-crf", "28", "-b:v", "0", "-cpu-used", "4"])
                else:
                    command.extend(["-c:v", "libx264", "-preset", "fast", "-crf", "18"])
                command.extend(["-pix_fmt", "yuv420p"])
            else:
                command.extend(["-c:v", "copy"])
            if source.format in {"mov", "mp4"}:
                command.extend(["-movflags", "+faststart"])
            command.extend(["-fs", str(self.config.max_video_bytes + 1), "-f", source.format, str(output_path)])
            try:
                subprocess.run(command, check=True, capture_output=True,
                               timeout=self.config.processing_timeout_seconds)
            except FileNotFoundError as exc:
                raise VideoModelError("FFmpeg is required for video processing", status_code=500) from exc
            except subprocess.TimeoutExpired as exc:
                raise VideoModelError("Video processing timed out", status_code=504) from exc
            except subprocess.CalledProcessError as exc:
                raise VideoModelError("FFmpeg could not process the returned video") from exc
            if output_path.stat().st_size > self.config.max_video_bytes:
                raise VideoModelError("Processed video exceeds the configured byte limit")
            return output_path.read_bytes()
