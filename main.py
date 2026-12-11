
import asyncio
import logging
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI
from starlette.concurrency import run_in_threadpool

from api.dependencies import get_temporary_image_store
from api.exception_handlers import (audio_transcription_error_handler,
                                    image_model_error_handler,
                                    text_model_error_handler,
                                    video_model_error_handler)
from api.routes.animation import router as animation_router
from api.routes.generation import router as generation_router
from api.routes.transcription import router as transcription_router
from config.logging import setup_logging
from service.exceptions import (AudioTranscriptionError, ImageModelError,
                                TextModelError, VideoModelError)

setup_logging()


async def cleanup_temporary_images() -> None:
    while True:
        try:
            await run_in_threadpool(get_temporary_image_store().cleanup)
        except (OSError, ValueError):
            logging.getLogger(__name__).exception("Temporary image cleanup failed")
        await asyncio.sleep(30)


@asynccontextmanager
async def lifespan(app: FastAPI):
    cleanup_task = asyncio.create_task(cleanup_temporary_images())
    try:
        yield
    finally:
        cleanup_task.cancel()
        with suppress(asyncio.CancelledError):
            await cleanup_task


app = FastAPI(
    title="AI-Service",
    description="API для генерации текста и изображений",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_exception_handler(VideoModelError, video_model_error_handler)
app.include_router(animation_router)

app.add_exception_handler(
    TextModelError,
    text_model_error_handler,
)

app.add_exception_handler(
    ImageModelError,
    image_model_error_handler,
)

app.add_exception_handler(
    AudioTranscriptionError,
    audio_transcription_error_handler,
)


app.include_router(
    generation_router,
    prefix="/api/v1",
    tags=["Generation"],
)

app.include_router(
    transcription_router,
    prefix="/api/v1",
    tags=["Transcription"],
)


@app.get("/health")
def health():
    """Проверяет доступность API-сервиса."""
    return {"status": "ok"}
