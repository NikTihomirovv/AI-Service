import io
import shutil
import subprocess

import av
import pytest
from PIL import Image, ImageChops, ImageOps, ImageStat

from config.dataclasses import VideoConfig
from service.ai_clients.ai_client_protocols import VideoOutput
from service.exceptions import VideoModelError
from service.video_processing import VideoProcessor


@pytest.fixture(scope="module")
def videos(tmp_path_factory):
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg is required for video processing tests")
    directory = tmp_path_factory.mktemp("video-fixtures")
    fixtures = {}
    for with_audio in (False, True):
        path = directory / f"source-{with_audio}.mp4"
        command = [
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=496x864:r=24:d=1",
        ]
        if with_audio:
            command.extend(["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1", "-c:a", "aac"])
        subprocess.run([*command, "-c:v", "libx264", "-threads", "2", str(path)], check=True)
        fixtures[with_audio] = path.read_bytes()
    return fixtures


def packets(video, stream_type):
    with av.open(io.BytesIO(video)) as container:
        stream = next(stream for stream in container.streams if stream.type == stream_type)
        return [bytes(packet) for packet in container.demux(stream) if packet.size]


@pytest.mark.parametrize("with_audio", [False, True])
def test_resize_preserves_timing_and_obeys_audio_flag(videos, with_audio):
    source = videos[True]
    processed = VideoProcessor(VideoConfig()).process(source, VideoOutput(480, 854, 1, with_audio))
    with av.open(io.BytesIO(source)) as container:
        original_frame = next(container.decode(video=0)).to_image()
    expected_crop = ImageOps.fit(original_frame, (480, 854), method=Image.Resampling.LANCZOS)
    with av.open(io.BytesIO(processed)) as container:
        stream = container.streams.video[0]
        assert (stream.width, stream.height) == (480, 854)
        assert stream.sample_aspect_ratio == 1
        assert stream.average_rate == 24
        assert stream.duration * stream.time_base == 1
        frames = list(container.decode(stream))
        assert len(frames) == 24
        difference = ImageChops.difference(frames[0].to_image(), expected_crop)
        assert max(ImageStat.Stat(difference).mean) < 8
        assert bool(container.streams.audio) is with_audio
    if with_audio:
        assert packets(processed, "audio") == packets(source, "audio")


@pytest.mark.parametrize("with_audio", [False, True])
def test_unchanged_video_is_returned_byte_for_byte(videos, with_audio):
    source = videos[with_audio]
    output = VideoOutput(496, 864, 1, with_audio)
    assert VideoProcessor(VideoConfig()).process(source, output) is source


def test_muting_matching_size_copies_video_packets(videos):
    source = videos[True]
    processed = VideoProcessor(VideoConfig()).process(source, VideoOutput(496, 864, 1))
    assert packets(processed, "video") == packets(source, "video")
    with av.open(io.BytesIO(processed)) as container:
        assert len(container.streams.audio) == 0


@pytest.mark.parametrize(("output", "config"), [
    (VideoOutput(720, 1280, 1), VideoConfig()),
    (VideoOutput(480, 854, 1), VideoConfig(max_source_dimension_deviation=0.02)),
    (VideoOutput(480, 854, 1), VideoConfig(max_source_aspect_ratio_deviation=0.01)),
])
def test_rejects_dimensions_or_ratio_outside_tolerance(videos, output, config):
    with pytest.raises(VideoModelError, match="differ too much"):
        VideoProcessor(config).process(videos[False], output)


def test_does_not_invent_missing_audio(videos):
    with pytest.raises(VideoModelError, match="no audio track"):
        VideoProcessor(VideoConfig()).process(videos[False], VideoOutput(480, 854, 1, True))
