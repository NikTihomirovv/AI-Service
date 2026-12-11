import asyncio
import base64
import io
import json
import os
from dataclasses import replace
from urllib.parse import urlsplit

import av
import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.dependencies import (get_image_animation_service, get_image_generation_service,
                              get_temporary_image_store, get_text_generation_service)
from config.dataclasses import VideoConfig
from main import app
from service.ai_clients.ai_client_protocols import VideoOutput
from service.ai_clients.provod_video_client import ProvodVideoClient
from service.exceptions import VideoModelError
from service.image_animation_service import ImageAnimationService
from service.public_video_assets import PublicVideoAssets
from service.temporary_images import TemporaryImageStore


@pytest.fixture
def image():
    buffer = io.BytesIO()
    Image.new("RGB", (320, 320), "red").save(buffer, "PNG")
    return buffer.getvalue()


def make_video(width, height, duration, *, extra_frames=0):
    buffer = io.BytesIO()
    with av.open(buffer, "w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=24)
        stream.width, stream.height = width, height
        stream.pix_fmt = "yuv420p"
        frame = av.VideoFrame.from_image(Image.new("RGB", (width, height), "red"))
        for index in range(duration * 24 + extra_frames):
            frame.pts = index
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return buffer.getvalue()


@pytest.fixture
def video():
    return make_video(1280, 720, 4)


MODEL_CATALOG = {"data": [{
    "id": "seedance-2.0",
    "available": True,
    "supported_sizes": ["1280x720", "720x1280", "1920x1080", "1080x1920", "854x480",
                        "480x854", "720x1680", "5040x2160"],
    "supported_resolutions": ["480p", "720p", "1080p", "4K"],
    "supported_aspect_ratios": ["16:9", "9:16", "21:9", "9:21"],
    "supported_durations": list(range(4, 16)),
    "supported_frame_images": ["first_frame", "last_frame"],
    "generate_audio": True,
}]}


@pytest.fixture
def api(tmp_path):
    store = TemporaryImageStore(str(tmp_path), 30, 4096)
    app.dependency_overrides[get_temporary_image_store] = lambda: store
    try:
        with TestClient(app) as client:
            yield client, store
    finally:
        app.dependency_overrides.clear()


def animate(client, image, **output):
    return client.post("/api/v1/images/animate", files={"file": ("untrusted", image)},
                       data={"prompt": " Move the camera ", "width": 1280, "height": 720,
                             "duration": 4, **output})


def use_mock(store, mock, *, timeout=10):
    config = VideoConfig(public_base_url="https://assets.example.com", timeout_seconds=timeout)
    app.dependency_overrides[get_image_animation_service] = lambda: ImageAnimationService(mock, store, config)


@pytest.mark.parametrize("output", [VideoOutput(1280, 720, 4), VideoOutput(720, 1280, 5)])
def test_animation_fetches_image_multiple_times_and_removes_it(api, image, output):
    client, store = api
    video = make_video(output.width, output.height, output.duration, extra_frames=1)

    class MockProvod:
        async def generate(self, url, prompt, requested):
            assert requested == output
            self.url = url
            assert prompt == "Move the camera"
            assert urlsplit(url).netloc == "assets.example.com"
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app)) as assets:
                for _ in range(2):
                    response = await assets.get(url)
                    assert response.status_code == 200
                    assert response.content == image
                    assert response.headers["content-type"] == "image/png"
                    assert response.headers["cache-control"] == "no-store"
            return video

    mock = MockProvod()
    use_mock(store, mock)
    response = animate(client, image, width=output.width, height=output.height, duration=output.duration)
    assert response.status_code == 200
    assert base64.b64decode(response.json()["video_base64"]) == video
    assert client.get(urlsplit(mock.url).path).status_code == 404
    assert not list(store.directory.iterdir())


def test_expired_unknown_and_malformed_tokens(api, image):
    client, store = api
    token = store.save(io.BytesIO(image))
    os.utime(store.directory / token, (1, 1))
    for value in (token, "f" * 64, "invalid", "x%2F..%2Fhealth"):
        assert client.get(f"/api/v1/assets/temporary/{value}").status_code == 404
    store.cleanup()
    assert not list(store.directory.iterdir())


@pytest.mark.parametrize(("behavior", "status"), [("failure", 502), ("timeout", 504), ("bad video", 502)])
def test_provider_failure_timeout_and_invalid_video_remove_image(api, image, behavior, status):
    client, store = api

    class MockProvod:
        async def generate(self, url, prompt, output):
            if behavior == "failure":
                raise VideoModelError("Mock Provod AI failure")
            if behavior == "timeout":
                await asyncio.sleep(10)
            return b"not a video"

    use_mock(store, MockProvod(), timeout=0.01 if behavior == "timeout" else 10)
    assert animate(client, image).status_code == status
    assert not list(store.directory.iterdir())


@pytest.mark.parametrize(("image", "status"), [(b"invalid", 422), (b"x" * 4097, 413)])
def test_invalid_image_does_not_call_provider(api, image, status):
    client, store = api
    use_mock(store, None)
    assert animate(client, image).status_code == status
    assert not list(store.directory.iterdir())


def test_missing_tunnel_and_existing_routes(api, image, monkeypatch):
    client, store = api
    monkeypatch.setenv("VIDEO_PUBLIC_BASE_URL", "")
    response = animate(client, image)
    assert response.status_code == 503
    assert "VIDEO_PUBLIC_BASE_URL" in response.json()["detail"]
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/openapi.json").status_code == 200

    class MockGeneration:
        def generate(self, prompt, **kwargs):
            return "mock result"

    app.dependency_overrides[get_text_generation_service] = MockGeneration
    app.dependency_overrides[get_image_generation_service] = MockGeneration
    assert client.post("/api/v1/text/generate", json={"prompt": "Hello"}).json() == {
        "text": "mock result"
    }
    assert client.post("/api/v1/images/generate", json={"prompt": "A tree", "width": 512, "height": 512}).json() == {
        "image_base64": "mock result"
    }


async def verified_image(url):
    assert url.startswith("https://")


@pytest.mark.parametrize(("output", "resolution", "ratio"), [
    (VideoOutput(1280, 720, 4), "720p", "16:9"),
    (VideoOutput(720, 1280, 7, generate_audio=True), "720p", "9:16"),
    (VideoOutput(1920, 1080, 15), "1080p", "16:9"),
    (VideoOutput(1080, 1920, 5), "1080p", "9:16"),
    (VideoOutput(854, 480, 4), "480p", "16:9"),
    (VideoOutput(480, 854, 4), "480p", "9:16"),
    (VideoOutput(720, 1680, 7), "720p", "9:21"),
    (VideoOutput(5040, 2160, 8), "4K", "21:9"),
])
def test_documented_provod_requests(output, resolution, ratio):
    calls = []
    video = b"mock video download"

    def respond(request):
        assert request.headers["Authorization"] == "Bearer mock-key"
        calls.append((request.method, request.url.path))
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json=MODEL_CATALOG)
        if request.method == "POST":
            assert json.loads(request.content) == {
                "model": "seedance-2.0", "prompt": "Animate", "duration": output.duration,
                "resolution": resolution, "aspect_ratio": ratio,
                "generate_audio": output.generate_audio,
                "frame_images": [{
                    "type": "image_url", "frame_type": "first_frame",
                    "image_url": {"url": "https://example.com/image"},
                }],
            }
            return httpx.Response(202, json={"id": "mock-job", "status": "pending"})
        if request.url.path.endswith("/content"):
            assert request.url.params["index"] == "0"
            return httpx.Response(200, headers={"Content-Type": "video/mp4"}, content=video)
        status = "in_progress" if len(calls) == 3 else "completed"
        return httpx.Response(200, json={"status": status})

    async def generate():
        async with httpx.AsyncClient(
            base_url="https://api.provod.ai/v1", headers={"Authorization": "Bearer mock-key"},
            transport=httpx.MockTransport(respond)
        ) as client:
            config = replace(VideoConfig(), poll_interval_seconds=0.001)
            return await ProvodVideoClient(client, config, verify_image=verified_image).generate(
                "https://example.com/image", "Animate", output
            )

    assert asyncio.run(generate()) == video
    assert calls == [
        ("GET", "/v1/videos/models"), ("POST", "/v1/videos"),
        ("GET", "/v1/videos/mock-job"), ("GET", "/v1/videos/mock-job"),
        ("GET", "/v1/videos/mock-job/content"),
    ]


def test_provod_does_not_retry_timed_out_create():
    posts = []

    def respond(request):
        if request.method == "POST":
            posts.append(request)
            raise httpx.ReadTimeout("mock timeout", request=request)
        return httpx.Response(200, json=MODEL_CATALOG)

    async def generate():
        async with httpx.AsyncClient(
            base_url="https://api.provod.ai/v1", transport=httpx.MockTransport(respond)
        ) as client:
            await ProvodVideoClient(client, VideoConfig(), verify_image=verified_image).generate(
                "https://example.com/image", "Animate", VideoOutput(1280, 720, 4)
            )

    with pytest.raises(VideoModelError) as error:
        asyncio.run(generate())
    assert error.value.status_code == 504
    assert len(posts) == 1


@pytest.mark.parametrize(("field", "value"), [
    ("width", 0), ("width", -1280), ("height", 0), ("height", -720),
    ("duration", 0), ("duration", -4),
])
def test_nonpositive_fields_are_rejected_before_provider(api, image, field, value):
    client, store = api
    use_mock(store, None)
    assert animate(client, image, **{field: value}).status_code == 422
    assert not list(store.directory.iterdir())


@pytest.mark.parametrize(("overrides", "detail"), [
    ({"width": 1279}, "size"),
    ({"width": 1280, "height": 800}, "size"),
    ({"duration": 3}, "duration"),
    ({"duration": 16}, "duration"),
])
def test_unsupported_output_cannot_create_paid_task(api, image, overrides, detail):
    client, store = api
    methods = []

    def respond(request):
        methods.append(request.method)
        assert request.url.path == "/v1/videos/models"
        return httpx.Response(200, json=MODEL_CATALOG)

    async def get_service():
        async with httpx.AsyncClient(
            base_url="https://api.provod.ai/v1", transport=httpx.MockTransport(respond)
        ) as transport:
            config = VideoConfig(public_base_url="https://assets.example.com")
            yield ImageAnimationService(
                ProvodVideoClient(transport, config, verify_image=verified_image), store, config
            )

    app.dependency_overrides[get_image_animation_service] = get_service
    response = animate(client, image, **overrides)
    assert response.status_code == 422
    assert detail in response.json()["detail"]
    assert methods == ["GET"]
    assert not list(store.directory.iterdir())


@pytest.mark.parametrize(("output", "detail"), [
    ({"width": 720, "height": 1280}, "expected 720x1280"),
    ({"duration": 5}, "expected 5s"),
])
def test_video_dimensions_and_duration_are_verified(api, image, video, output, detail):
    client, store = api

    class MockProvod:
        async def generate(self, url, prompt, requested):
            return video

    use_mock(store, MockProvod())
    response = animate(client, image, **output)
    assert response.status_code == 502
    assert detail in response.json()["detail"]
    assert not list(store.directory.iterdir())


@pytest.mark.parametrize("failure", ["unreachable", "wrong bytes", "redirect", "truncated"])
def test_unavailable_public_image_prevents_paid_provod_post(api, image, failure):
    client, store = api
    methods = []

    def provider(request):
        methods.append(request.method)
        assert request.url.path == "/v1/videos/models"
        return httpx.Response(200, json=MODEL_CATALOG)

    def public(request):
        assert request.method == "GET"
        assert "Authorization" not in request.headers
        if failure == "unreachable":
            raise httpx.ConnectError("unavailable tunnel", request=request)
        if failure == "redirect":
            return httpx.Response(302, headers={"Location": "https://example.com/"})
        body = image[:-1] if failure == "truncated" else b"wrong bytes"
        return httpx.Response(200, headers={"Content-Type": "image/png"}, content=body)

    async def get_service():
        config = VideoConfig(public_base_url="https://assets.example.com")
        async with (
            httpx.AsyncClient(base_url="https://api.provod.ai/v1", transport=httpx.MockTransport(provider)) as remote,
            httpx.AsyncClient(transport=httpx.MockTransport(public)) as public_client,
        ):
            assets = PublicVideoAssets(public_client, store)
            yield ImageAnimationService(
                ProvodVideoClient(remote, config, verify_image=assets.verify), store, config
            )

    app.dependency_overrides[get_image_animation_service] = get_service
    response = animate(client, image)
    assert response.status_code == 503
    assert methods == ["GET"]
    assert not list(store.directory.iterdir())


def test_managed_tunnel_address_is_reloaded_and_fails_closed(tmp_path, monkeypatch):
    from config.loader import load_config

    address = tmp_path / "VIDEO_PUBLIC_BASE_URL"
    monkeypatch.setenv("VIDEO_PUBLIC_BASE_URL_FILE", str(address))
    monkeypatch.setenv("VIDEO_PUBLIC_BASE_URL", "https://stale.example.com")
    assert load_config().video.public_base_url == ""
    for domain in ("first.app.lhr.life", "second.app.lhr.life"):
        address.write_text(f"https://{domain}\n", encoding="ascii")
        assert load_config().video.public_base_url == f"https://{domain}"
    address.unlink()
    assert load_config().video.public_base_url == ""


def test_public_image_probe_retries_transient_gateway_failure(api, image):
    _, store = api
    token = store.save(io.BytesIO(image))
    calls = []

    def public(request):
        calls.append(request.method)
        if len(calls) == 1:
            return httpx.Response(502)
        return httpx.Response(200, headers={"Content-Type": "image/png"}, content=image)

    async def verify():
        async with httpx.AsyncClient(transport=httpx.MockTransport(public)) as client:
            await PublicVideoAssets(client, store).verify(f"https://assets.example.com/temporary/{token}")

    asyncio.run(verify())
    assert calls == ["GET", "GET"]


@pytest.mark.parametrize(("form", "expected"), [({}, False), ({"generate_audio": "true"}, True)])
def test_audio_form_flag_is_forwarded_to_service(api, image, form, expected):
    client, _ = api

    class MockAnimationService:
        async def animate(self, source, prompt, output):
            assert output.generate_audio is expected
            return "encoded-video"

    app.dependency_overrides[get_image_animation_service] = MockAnimationService
    response = animate(client, image, **form)
    assert response.status_code == 200 and response.json() == {"video_base64": "encoded-video"}


def test_audio_requested_on_unsupported_model_prevents_post():
    model = {**MODEL_CATALOG["data"][0], "generate_audio": False}

    def respond(request):
        assert request.method == "GET" and request.url.path.endswith("/models")
        return httpx.Response(200, json={"data": [model]})

    async def generate():
        async with httpx.AsyncClient(
            base_url="https://api.provod.ai/v1", transport=httpx.MockTransport(respond)
        ) as client:
            await ProvodVideoClient(client, VideoConfig(), verify_image=verified_image).generate(
                "https://example.com/image", "Animate", VideoOutput(1280, 720, 4, generate_audio=True)
            )

    with pytest.raises(VideoModelError, match="does not support audio") as error:
        asyncio.run(generate())
    assert error.value.status_code == 422
