import shutil
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile

from api.dependencies import get_transcription_service
from api.schemas.transcription import TranscriptionResponse
from service.transcription_service import TranscriptionService

router = APIRouter()


async def get_lyrics(
    request: Request, lyrics: Annotated[str | None, Form()] = None,
) -> str | None:
    # FastAPI converts an empty optional form field to None. Preserve its presence
    # so an explicitly empty lyrics cannot silently select recognition instead.
    if lyrics is None and "lyrics" in await request.form():
        return ""
    return lyrics


async def get_language(
    request: Request,
    language: Annotated[str | None, Form(pattern=r"^[a-z]{2}$")] = None,
) -> str | None:
    if language is None and "language" in await request.form():
        raise HTTPException(status_code=422, detail="language: ожидается код языка, например ru или en")
    return language


@router.post(
    "/audio/transcribe",
    response_model=TranscriptionResponse,
)
def transcribe_audio(
    file: Annotated[UploadFile, File()],
    service: Annotated[
        TranscriptionService,
        Depends(get_transcription_service),
    ],
    lyrics: Annotated[str | None, Depends(get_lyrics)] = None,
    language: Annotated[str | None, Depends(get_language)] = None,
) -> TranscriptionResponse:
    """Принимает аудиофайл и необязательный текст песни."""

    suffix = Path(file.filename or "").suffix

    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            audio_path = Path(temp_dir) / f"audio{suffix}"

            with audio_path.open("wb") as output:
                shutil.copyfileobj(file.file, output)

            words = service.transcribe(
                audio_path=audio_path,
                lyrics=lyrics,
                language=language,
            )
    finally:
        file.file.close()

    return TranscriptionResponse(words=words)
