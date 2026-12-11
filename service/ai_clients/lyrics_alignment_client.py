"""Align supplied lyrics using optional ASR phrase boundaries."""
import logging
from pathlib import Path
from threading import Lock

from config.dataclasses import AlignmentConfig
from service.exceptions import AudioTranscriptionError
from service.transcription_validation import validate_words
from service.phrase_matching import match_phrases

logger = logging.getLogger(__name__)


class LyricsAlignmentClient:
    def __init__(self, config: AlignmentConfig, recognizer_factory=None):
        self.config = config
        self.recognizer_factory = recognizer_factory
        self.model = None
        self.metadata = None
        self._model_language = config.language
        self._lock = Lock()

    def transcribe(self, audio_path: Path, lyrics: str | None = None,
                   language: str | None = None) -> list[dict]:
        if lyrics is None or not lyrics.split():
            raise AudioTranscriptionError("Для выравнивания требуется непустой lyrics")
        original = lyrics.split()
        # Нормализуем только пробелы. Регистр, пунктуация и повторы сохраняются.
        text = " ".join(original)
        language = language if language is not None else self.config.language
        try:
            from whisperx.alignment import align, load_align_model
            from whisperx.audio import SAMPLE_RATE, load_audio

            with self._lock:
                audio = load_audio(str(audio_path))
                duration = len(audio) / SAMPLE_RATE
                if not 0 < duration <= self.config.max_duration_seconds:
                    raise AudioTranscriptionError(
                        "Длительность аудио вне лимита alignment.max_duration_seconds"
                    )
                segments = [{"text": text, "start": 0.0, "end": duration}]
                if self.recognizer_factory is not None:
                    report = {}
                    recognized = self.recognizer_factory().transcribe(
                        audio_path, language=language,
                    )
                    report["recognized_words"] = recognized
                    segments = match_phrases(lyrics, recognized, duration, report)
                if self.model is None or self._model_language != language:
                    # Keep only one model in memory; never mutate shared config.
                    self.model = None
                    self.metadata = None
                    model, metadata = load_align_model(
                        language_code=language, device=self.config.device,
                        model_name=self.config.model if language == self.config.language else None,
                    )
                    self.model, self.metadata = model, metadata
                    self._model_language = language
                aligned = []
                for segment in segments:
                    first = max(0, int(segment["start"] * SAMPLE_RATE))
                    last = min(len(audio), int(segment["end"] * SAMPLE_RATE))
                    if last <= first:
                        raise AudioTranscriptionError("Empty audio phrase")
                    fragment = audio[first:last]
                    offset = first / SAMPLE_RATE
                    fragment_duration = len(fragment) / SAMPLE_RATE
                    result = align(
                        [{"text": segment["text"], "start": 0.0,
                          "end": fragment_duration}],
                        self.model, self.metadata, fragment, self.config.device,
                        interpolate_method="ignore", return_char_alignments=False,
                    )
                    words = result["word_segments"]
                    validate_words(words, expected=segment["text"].split(),
                                   duration=fragment_duration)
                    for item in words:
                        if item["start"] < 0 or item["end"] > fragment_duration:
                            logger.warning("Word timestamps exceed phrase boundaries")
                        aligned.append({**item, "start": float(item["start"]) + offset,
                                        "end": float(item["end"]) + offset})
                validate_words(aligned, expected=original, duration=duration)
                return [
                    {"word": word, "start": float(item["start"]), "end": float(item["end"])}
                    for word, item in zip(original, aligned, strict=True)
                ]
        except AudioTranscriptionError:
            raise
        except Exception as exc:
            # Не логируем исключение движка: оно может содержать исходные lyrics.
            logger.error("Ошибка forced alignment: %s", type(exc).__name__)
            raise AudioTranscriptionError(
                "Не удалось выровнять lyrics: проверьте аудио, язык, модель и зависимости"
            ) from exc

    def close(self) -> None:
        with self._lock:
            self.model = None
            self.metadata = None
