import asyncio
import base64
import io
import json
import os
from dataclasses import replace
from unittest.mock import AsyncMock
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
    store = TemporaryImageStore(str(tmp_path), 30, 10 * 1024 * 1024)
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
    if mock is not None:
        mock.validate_output = AsyncMock(return_value=None)
    app.dependency_overrides[get_image_animation_service] = lambda: ImageAnimationService(mock, store, config)


@pytest.mark.parametrize("output", [
    VideoOutput(1280, 720, 4), VideoOutput(720, 1280, 5), VideoOutput(480, 854, 10),
])
def test_animation_fetches_image_multiple_times_and_removes_it(api, image, output):
    client, store = api
    if output.width == 480:
        source = io.BytesIO()
        Image.new("RGB", (1024, 1536), "red").save(source, "PNG")
        image = source.getvalue()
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
                    with Image.open(io.BytesIO(response.content)) as published:
                        assert published.size == (requested.width, requested.height)
                        assert published.getpixel((0, 0)) == (255, 0, 0)
                    assert response.content == store.read(url.rsplit("/", 1)[1])[0]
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
    store.max_bytes = 4096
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
    return url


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
def test_unsupported_output_cannot_create_paid_task(api, image, overrides, detail, monkeypatch):
    monkeypatch.setattr("service.image_normalizer.ImageNormalizer.normalize",
                        lambda *args: pytest.fail("Normalization before parameter validation"))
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


@pytest.mark.parametrize("failure", ["unreachable", "wrong bytes", "redirect", "truncated", "wrong MIME"])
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
        if failure == "wrong MIME":
            return httpx.Response(200, headers={"Content-Type": "image/jpeg"}, content=image)
        expected, _ = store.read(request.url.path.rsplit("/", 1)[1])
        body = expected[:-1] if failure == "truncated" else b"wrong bytes"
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


def test_rotation_during_probe_rechecks_and_posts_only_new_url(api, image, tmp_path):
    _, store = api
    state = tmp_path / "origin"
    state.write_text("https://first.example.com")
    token = store.save(io.BytesIO(image))
    path = f"/api/v1/assets/temporary/{token}"
    probes, posts = [], []

    def public(request):
        probes.append(request.url.host)
        assert request.url.path == path
        state.write_text("https://second.example.com")
        return httpx.Response(200, headers={"Content-Type": "image/png"}, content=image)

    def provider(request):
        if request.method == "POST":
            posts.append(json.loads(request.content)["frame_images"][0]["image_url"]["url"])
            raise httpx.RemoteProtocolError("lost response")
        return httpx.Response(200, json=MODEL_CATALOG)

    async def generate():
        async with (
            httpx.AsyncClient(base_url="https://mock.invalid", transport=httpx.MockTransport(provider)) as remote,
            httpx.AsyncClient(transport=httpx.MockTransport(public)) as client,
        ):
            assets = PublicVideoAssets(client, store, str(state))
            await ProvodVideoClient(remote, VideoConfig(), verify_image=assets.verify).generate(
                "https://stale.example.com" + path, "Animate", VideoOutput(1280, 720, 4)
            )

    with pytest.raises(VideoModelError, match="communicate"):
        asyncio.run(generate())
    assert probes == ["first.example.com", "second.example.com"]
    assert posts == ["https://second.example.com" + path]


def test_managed_tunnel_waits_for_recovery(tmp_path, monkeypatch):
    from service.public_video_assets import wait_for_origin
    from config.loader import read_tunnel_address

    state = tmp_path / "origin"
    state.write_text("https://expired.example.com")
    os.utime(state, (1, 1))
    monkeypatch.setenv("VIDEO_TUNNEL_STATE_MAX_AGE", "20")
    assert not read_tunnel_address(str(state))

    async def recover():
        task = asyncio.create_task(wait_for_origin(str(state)))
        await asyncio.sleep(0)
        assert not task.done()
        state.write_text("https://new.example.com/")
        return await task

    assert asyncio.run(recover()) == "https://new.example.com"


@pytest.mark.parametrize("value", ["", "http://host", "https://user:secret@host", "https://host/path",
                                   "https://host?key=value", "https://host#fragment", "https://host:bad"])
def test_invalid_managed_origin_fails_closed(value, tmp_path, monkeypatch, caplog):
    from service.public_video_assets import wait_for_origin

    state = tmp_path / "origin"
    state.write_text(value)
    monkeypatch.setattr("service.public_video_assets.RECOVERY_SECONDS", 0.01)
    with pytest.raises(VideoModelError) as error:
        asyncio.run(wait_for_origin(str(state)))
    assert error.value.status_code == 503
    assert "secret" not in caplog.text


def test_probe_deadline_and_redaction(api, image, monkeypatch, caplog):
    _, store = api
    token = store.save(io.BytesIO(image))
    monkeypatch.setattr("service.public_video_assets.VERIFY_SECONDS", 0.05)

    async def public(request):
        await asyncio.sleep(5)

    async def verify():
        async with httpx.AsyncClient(transport=httpx.MockTransport(public)) as client:
            await PublicVideoAssets(client, store).verify(f"https://host/api/v1/assets/temporary/{token}")

    with pytest.raises(VideoModelError) as error:
        asyncio.run(verify())
    assert error.value.status_code == 503
    assert "deadline exceeded" in caplog.text and token not in caplog.text


def test_slow_download_cancelled_when_tunnel_disappears(api, image, tmp_path):
    _, store = api
    state = tmp_path / "origin"
    state.write_text("https://old.example.com")
    token = store.save(io.BytesIO(image))
    cancelled = []

    async def public(request):
        if request.url.host == "old.example.com":
            state.unlink()
            try:
                await asyncio.sleep(10)
            finally:
                cancelled.append(True)
                state.write_text("https://new.example.com")
        return httpx.Response(200, headers={"Content-Type": "image/png"}, content=image)

    async def verify():
        async with httpx.AsyncClient(transport=httpx.MockTransport(public)) as client:
            assets = PublicVideoAssets(client, store, str(state))
            return await asyncio.wait_for(assets.verify(f"https://old.example.com/{token}"), 5)

    assert asyncio.run(verify()) == f"https://new.example.com/api/v1/assets/temporary/{token}"
    assert cancelled == [True]


def test_optimized_frame_verified_before_single_post(api, video):
    client, store = api
    store.max_bytes = 10 * 1024 * 1024
    source = io.BytesIO()
    Image.new("RGB", (1280, 720), "gold").save(source, "PNG", compress_level=0)
    posts = []

    def provider(request):
        if request.method == "POST":
            payload = json.loads(request.content)
            url = payload["frame_images"][0]["image_url"]["url"]
            posts.append(url)
            assert url.endswith(".webp")
            data, mime = store.read(url.rsplit("/", 1)[1])
            assert mime == "image/webp" and len(data) <= 200 * 1024
            assert Image.open(io.BytesIO(data)).size == (1280, 720)
            return httpx.Response(202, json={"id": "job", "status": "pending"})
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json=MODEL_CATALOG)
        if request.url.path.endswith("/content"):
            return httpx.Response(200, headers={"Content-Type": "video/mp4"}, content=video)
        return httpx.Response(200, json={"status": "completed"})

    async def get_service():
        config = VideoConfig(public_base_url="https://assets.example.com", poll_interval_seconds=0.001)
        async with (
            httpx.AsyncClient(base_url="https://mock.invalid", transport=httpx.MockTransport(provider)) as remote,
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app)) as public,
        ):
            assets = PublicVideoAssets(public, store)
            yield ImageAnimationService(
                ProvodVideoClient(remote, config, verify_image=assets.verify), store, config
            )

    app.dependency_overrides[get_image_animation_service] = get_service
    response = animate(client, source.getvalue())
    assert response.status_code == 200 and len(posts) == 1
    assert not list(store.directory.iterdir())


def test_uncompressible_frame_rejected_before_provider(api):
    client, store = api
    store.max_bytes = 10 * 1024 * 1024
    source = io.BytesIO()
    Image.effect_noise((1080, 1920), 90).save(source, "PNG")
    mock = AsyncMock()
    use_mock(store, mock)
    response = animate(client, source.getvalue(), width=1080, height=1920)
    mock.generate.assert_not_called()
    assert response.status_code == 413
    assert "minimum quality 65" in response.json()["detail"]
    assert not list(store.directory.iterdir())


@pytest.mark.parametrize(("body", "expected"), [
    ({"error": {"code": "API_KEY_SPEND_LIMIT_EXCEEDED", "limit": 420,
                "resetAt": "2026-12-14T00:00:00Z", "message": "secret-value"}}, "limit exceeded"),
    ({"code": "INSUFFICIENT_BALANCE", "availableBalance": 100, "currency": "RUB",
      "message": "secret-value"}, "payment required"),
    ({"error": {"code": "secret-value", "limit": "secret-value"}}, "payment required"),
    ("<html>secret-value</html>", "payment required"),
])
def test_payment_required_safe_diagnostics(api, image, caplog, body, expected):
    client, store = api
    calls = []
    caplog.set_level("INFO", logger="service.ai_clients.provod_video_client")

    def provider(request):
        calls.append(request.method)
        if request.method == "GET":
            return httpx.Response(200, json=MODEL_CATALOG)
        content = body if isinstance(body, str) else json.dumps(body)
        return httpx.Response(402, content=content, headers={"X-Debug": "secret-value"})

    async def get_service():
        config = VideoConfig(public_base_url="https://assets.example.com")
        async with httpx.AsyncClient(
            base_url="https://mock.invalid", transport=httpx.MockTransport(provider),
            headers={"Authorization": "Bearer secret-value"},
        ) as remote:
            yield ImageAnimationService(
                ProvodVideoClient(remote, config, verify_image=verified_image), store, config
            )

    app.dependency_overrides[get_image_animation_service] = get_service
    response = animate(client, image, width=1080, height=1920, duration=8)
    assert response.status_code == 402 and expected in response.json()["detail"]
    assert calls == ["GET", "POST"]
    assert not list(store.directory.iterdir())
    logs = caplog.text
    assert "model=seedance-2.0 resolution=1080p aspect_ratio=9:16 duration=8s generate_audio=False" in logs
    assert "HTTP 402" in logs
    assert "secret-value" not in logs + response.text
    assert "Move the camera" not in logs and "assets.example.com" not in logs
    if expected == "limit exceeded":
        assert "API_KEY_SPEND_LIMIT_EXCEEDED" in logs and "420" in logs and "2026-12-14" in logs
    elif isinstance(body, dict) and "availableBalance" in body:
        assert "INSUFFICIENT_BALANCE" in logs and "availableBalance" in logs
    else:
        assert "unclassified" in logs


@pytest.mark.parametrize("error_code", ["VIDEO_INPUT_UNAVAILABLE", "VIDEO_UPSTREAM_TIMEOUT", "secret-value"])
def test_failed_job_diagnostics(api, image, caplog, error_code):
    client, store = api
    caplog.set_level("INFO", logger="service.ai_clients.provod_video_client")
    methods = []
    statuses = iter(["in_progress", "in_progress", "failed"])

    def provider(request):
        methods.append(request.method)
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json=MODEL_CATALOG)
        if request.method == "POST":
            return httpx.Response(202, json={"id": "job123", "status": "pending"})
        assert request.url.path == "/videos/job123"
        return httpx.Response(200, json={"status": next(statuses), "error_code": error_code,
                                         "error": "Bearer secret-value https://example.org/secret-value"})

    async def get_service():
        config = VideoConfig(public_base_url="https://assets.example.com", poll_interval_seconds=0.001)
        async with httpx.AsyncClient(base_url="https://mock.invalid",
                                     transport=httpx.MockTransport(provider)) as remote:
            yield ImageAnimationService(
                ProvodVideoClient(remote, config, verify_image=verified_image), store, config
            )

    app.dependency_overrides[get_image_animation_service] = get_service
    response = animate(client, image)
    assert response.status_code == 502
    assert methods == ["GET", "POST", "GET", "GET", "GET"]
    assert "secret-value" not in response.text + caplog.text
    assert "id=job123" in response.text and "Animation failed (502)" in caplog.text
    assert caplog.text.count("status=in_progress") == 1
    assert "status=failed waited=" in caplog.text
    if error_code.startswith("VIDEO_"):
        assert error_code in response.text and error_code in caplog.text
    assert not list(store.directory.iterdir())


@pytest.mark.parametrize("status", ["completed", "failed", "in_progress"])
def test_recover_existing_video_get_only(tmp_path, video, status, capsys):
    from scripts.recover_video import recover

    target = tmp_path / "recovered_animation.mp4"
    paths = []

    def provider(request):
        assert request.method == "GET"
        paths.append(request.url.path)
        if request.url.path == "/videos/job123":
            return httpx.Response(200, json={"id": "job123", "status": status, "generation_id": "gen-123",
                                             "error": "secret-value"})
        if request.url.path == "/generation":
            assert request.url.params["id"] == "gen-123"
            return httpx.Response(200, json={"data": {"total_cost": 42, "currency": "RUB"}})
        assert request.url.params["index"] == "0"
        return httpx.Response(200, headers={"Content-Type": "video/mp4"}, content=video)

    async def run():
        async with httpx.AsyncClient(base_url="https://mock.invalid",
                                     transport=httpx.MockTransport(provider)) as remote:
            await recover(remote, "job123", target)

    asyncio.run(run())
    out = capsys.readouterr().out
    assert "secret-value" not in out and "42 RUB" in out
    assert paths == ["/videos/job123", "/generation"] + (["/videos/job123/content"] if status == "completed" else [])
    if status == "completed":
        assert target.read_bytes() == video
        assert "1280x720 duration=4.000s fps=24 frames=96 audio_tracks=0" in out
    else:
        assert not target.exists()


def test_wrong_dimensions_after_optimization_never_published(api, image, monkeypatch):
    from service.image_optimizer import OptimizedImage

    client, store = api
    mock = AsyncMock()
    use_mock(store, mock)
    monkeypatch.setattr("service.image_optimizer.ImageOptimizer.optimize",
                        lambda self, data: OptimizedImage(image, "image/png", ".png", None))
    monkeypatch.setattr(store, "save_bytes", lambda *args: pytest.fail("Published invalid frame"))
    assert animate(client, image).status_code == 422
    mock.generate.assert_not_called()
    assert not list(store.directory.iterdir())
