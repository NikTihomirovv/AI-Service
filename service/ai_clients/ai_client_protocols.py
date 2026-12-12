
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


class TextModelClientProtocol(Protocol):
    """Контракт для взаимодействия с текстовой моделью."""

    def generate(self, prompt: str) -> str:
        """Генерирует текст по запросу."""
        ...

    def close(self) -> None:
        """Освобождает ресурсы клиента."""
        ...


class ImageModelClientProtocol(Protocol):
    """Контракт для взаимодействия с моделью изображений."""

    def generate(
        self,
        prompt: str,
        resolution: tuple[int, int],
    ) -> str:
        """Генерирует изображение в формате Base64."""
        ...

    def close(self) -> None:
        """Освобождает ресурсы клиента."""
        ...


class AudioTranscriptionClientProtocol(Protocol):
    """Контракт для распознавания аудио."""

    def transcribe(
        self,
        audio_path: Path,
        lyrics: str | None = None,
        language: str | None = None,
        ) -> list[dict]:
        """Распознаёт аудио и возвращает слова с таймкодами."""
        ...

    def close(self) -> None:
        """Освобождает ресурсы клиента."""
        ...


@dataclass(frozen=True)
class VideoOutput:
    width: int
    height: int
    duration: int
    generate_audio: bool = False


class VideoModelClientProtocol(Protocol):
    async def validate_output(self, output: VideoOutput) -> None:
        ...

    async def generate(self, image_url: str, prompt: str, output: VideoOutput) -> bytes:
        ...
