
import os
from collections.abc import AsyncIterator, Iterator
from functools import lru_cache
from urllib.parse import urlsplit

import httpx
from fastapi import Depends

from config.loader import load_config
from service.ai_clients.ollama_client import OllamaClient
from service.ai_clients.pollinations_client import PollinationsClient
from service.ai_clients.provod_image_client import ProvodImageClient
from service.ai_clients.whisper_client import WhisperClient
from service.generation_service import (ImageGenerationService,
                                        TextGenerationService)
from service.transcription_service import TranscriptionService
from service.ai_clients.provod_text_client import ProvodTextClient
from service.ai_clients.lyrics_alignment_client import LyricsAlignmentClient
from service.ai_clients.provod_video_client import ProvodVideoClient
from service.exceptions import VideoModelError
from service.image_animation_service import ImageAnimationService
from service.public_video_assets import PublicVideoAssets
from service.temporary_images import TemporaryImageStore


@lru_cache(maxsize=1)
def get_temporary_image_store() -> TemporaryImageStore:
    config = load_config().video
    return TemporaryImageStore(
        config.temporary_directory, config.image_ttl_seconds, config.max_image_bytes
    )


async def get_image_animation_service(
    store: TemporaryImageStore = Depends(get_temporary_image_store),
) -> AsyncIterator[ImageAnimationService]:
    config = load_config()
    try:
        url = urlsplit(config.video.public_base_url)
        valid_url = (
            url.scheme == "https" and url.hostname and not url.username
            and url.password is None and url.path in ("", "/")
            and not url.query and not url.fragment
            and not any(char.isspace() for char in config.video.public_base_url)
        )
        url.port
    except ValueError:
        valid_url = False
    if not valid_url:
        raise VideoModelError(
            "Video tunnel unavailable. Start the managed tunnel or set VIDEO_PUBLIC_BASE_URL",
            status_code=503,
        )
    api_key = os.getenv("PROVOD_API_KEY", "").strip()
    if not api_key:
        raise VideoModelError("Set PROVOD_API_KEY to enable video generation", status_code=503)
    async with httpx.AsyncClient(
        base_url=config.provod.base_url,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=30.0,
    ) as client, httpx.AsyncClient(follow_redirects=False) as public_client:
        assets = PublicVideoAssets(public_client, store)
        yield ImageAnimationService(
            ProvodVideoClient(client, config.video, verify_image=assets.verify), store, config.video
        )

@lru_cache(maxsize=1)
def get_whisper_client() -> WhisperClient:
    """Возвращает единственный экземпляр WhisperClient."""

    config = load_config()
    return WhisperClient(config.whisper)



def get_text_generation_service() -> Iterator[TextGenerationService]:
    """Выбирает провайдера генерации текста."""

    config = load_config()

    if config.text_provider == "provod":
        client = ProvodTextClient(
            api_key=os.environ["PROVOD_API_KEY"],
            base_url=config.provod.base_url,
            model=config.provod.text_model,
        )

    elif config.text_provider == "ollama":
        client = OllamaClient(config.ollama)

    else:
        raise ValueError(
            f"Неизвестный текстовый провайдер: "
            f"{config.text_provider}"
        )

    try:
        yield TextGenerationService(client)
    finally:
        client.close()



def get_image_generation_service() -> Iterator[ImageGenerationService]:
    """Выбирает провайдера генерации изображений."""

    config = load_config()

    if config.image_provider == "provod":
        client = ProvodImageClient(
            api_key=os.environ["PROVOD_API_KEY"],
            base_url=config.provod.base_url,
            model=config.provod.model,
        )

    elif config.image_provider == "pollinations":
        client = PollinationsClient(config.pollinations)

    else:
        raise ValueError(
            f"Неизвестный провайдер: {config.image_provider}"
        )

    try:
        yield ImageGenerationService(client)
    finally:
        client.close()



@lru_cache(maxsize=1)
def get_alignment_client() -> LyricsAlignmentClient:
    return LyricsAlignmentClient(load_config().alignment, recognizer_factory=get_whisper_client)


def get_transcription_service() -> TranscriptionService:
    """Модели загружаются лениво только для выбранного режима."""
    return TranscriptionService(
        client_factory=get_whisper_client,
        alignment_client=get_alignment_client(),
    )
