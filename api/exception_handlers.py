
import logging

from fastapi import Request
from fastapi.responses import JSONResponse

from service.exceptions import (AudioTranscriptionError, ImageModelError,
                                TextModelError, VideoModelError)

logger = logging.getLogger(__name__)


def video_model_error_handler(request: Request, exc: VideoModelError) -> JSONResponse:
    if exc.status_code == 502:
        logger.error("Animation failed (502): %s", exc)
    elif exc.status_code == 503:
        logger.warning("Animation unavailable (503): %s", exc)
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": "VIDEO_MODEL_ERROR", "detail": str(exc)},
    )


def text_model_error_handler(
    request: Request,
    exc: TextModelError,
) -> JSONResponse:
    """Обрабатывает ошибки текстовой модели."""

    logger.error("Text model error: %s", exc)

    return JSONResponse(
        status_code=502,
        content={
            "error": "TEXT_MODEL_ERROR",
            "detail": str(exc),
        },
    )


def image_model_error_handler(
    request: Request,
    exc: ImageModelError,
) -> JSONResponse:
    """Обрабатывает ошибки модели изображений."""

    logger.error("Image model error: %s", exc)

    return JSONResponse(
        status_code=502,
        content={
            "error": "IMAGE_MODEL_ERROR",
            "detail": str(exc),
        },
    )


def audio_transcription_error_handler(
    request: Request,
    exc: AudioTranscriptionError,
) -> JSONResponse:
    """Обрабатывает ошибки распознавания аудио."""

    logger.error("Audio transcription error: %s", exc)

    return JSONResponse(
        status_code=502,
        content={
            "error": "AUDIO_TRANSCRIPTION_ERROR",
            "detail": str(exc),
        },
    )
