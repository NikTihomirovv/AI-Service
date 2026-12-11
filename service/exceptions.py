class VideoModelError(Exception):
    def __init__(self, detail: str, *, status_code: int = 502):
        super().__init__(detail)
        self.status_code = status_code


class TextModelError(Exception):
    """Ошибка при генерации текста."""


class ImageModelError(Exception):
    """Ошибка при генерации изображения."""


class AudioTranscriptionError(Exception):
    """Ошибка при распознавании аудио."""
