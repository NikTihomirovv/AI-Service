"""Общие инварианты результата транскрибации и выравнивания."""
import logging
import math
from numbers import Real

from service.exceptions import AudioTranscriptionError


logger = logging.getLogger(__name__)

def validate_words(words: list[dict], expected: list[str] | None = None,
                   duration: float | None = None) -> None:
    if not isinstance(words, list) or any(not isinstance(w, dict) for w in words):
        raise AudioTranscriptionError("Некорректный список слов")
    if expected is not None and [w.get("word") for w in words] != expected:
        raise AudioTranscriptionError("Не удалось выровнять все слова lyrics без изменений")
    previous = -1.0
    for index, word in enumerate(words):
        start, end = word.get("start"), word.get("end")
        if (not isinstance(word.get("word"), str) or not word["word"].strip()
                or any(isinstance(t, bool) or not isinstance(t, Real)
                       or not math.isfinite(t) for t in (start, end))):
            raise AudioTranscriptionError(f"Нет корректных меток у слова №{index + 1}")
        if not (0 <= start < end) or start < previous or (duration is not None and end > duration):
            logger.warning(
                f"Некорректные временные метки слова №{index + 1}: "
                f"start={start!r}, end={end!r}, "
                f"previous_start={previous!r}, duration={duration!r}"
            )
        previous = start
