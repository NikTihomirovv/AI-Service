import logging
import time
from collections.abc import Callable
from pathlib import Path

from service.ai_clients.ai_client_protocols import \
    AudioTranscriptionClientProtocol
from service.exceptions import AudioTranscriptionError
from service.transcription_validation import validate_words

logger = logging.getLogger(__name__)


class TranscriptionService:
    """Сервис распознавания аудио."""

    def __init__(
        self, client: AudioTranscriptionClientProtocol | None = None,
        alignment_client: AudioTranscriptionClientProtocol | None = None,
        client_factory: Callable[[], AudioTranscriptionClientProtocol] | None = None,
    ):
        self.client = client
        self.alignment_client = alignment_client
        self.client_factory = client_factory

    def transcribe(
        self,
        audio_path: Path,
        lyrics: str | None = None,
        language: str | None = None,
    ) -> list[dict]:
        """Распознаёт аудио через выбранную модель."""

        start = time.perf_counter()

        logger.info("Начало распознавания аудио")

        try:
            if lyrics is not None:
                if not lyrics.split():
                    raise AudioTranscriptionError("lyrics не должен быть пустым")
                client = self.alignment_client
                if client is None:
                    raise AudioTranscriptionError("Клиент выравнивания не настроен")
            else:
                client = self.client or (self.client_factory() if self.client_factory else None)
                if client is None:
                    raise AudioTranscriptionError("Клиент распознавания не настроен")
            result = client.transcribe(
                audio_path=audio_path,
                lyrics=lyrics,
                language=language,
            )
            validate_words(result, expected=lyrics.split() if lyrics is not None else None)
        except Exception:
            logger.exception("Ошибка распознавания аудио")
            raise

        duration = time.perf_counter() - start

        logger.info(
            "Распознавание завершено за %.2f сек.",
            duration,
        )

        return result
