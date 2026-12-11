"""Match supplied lyric lines to monotonic ASR word anchors."""
from collections import Counter
from difflib import SequenceMatcher
import logging
import re

from service.transcription_validation import validate_words

logger = logging.getLogger(__name__)

def normalize(word):
    return re.sub(r"[^\w]", "", word.casefold().replace("ё", "е"))


def match_phrases(lyrics, recognized, duration, diagnostics):
    validate_words(recognized, duration=duration)
    lines = [line.split() for line in lyrics.splitlines() if line.strip()]
    original = [word for line in lines for word in line]
    source = [normalize(word) for word in original]
    target = [normalize(word["word"]) for word in recognized]
    anchors = {}
    changes = []
    for tag, a, b, c, d in SequenceMatcher(None, source, target, autojunk=False).get_opcodes():
        if tag == "equal":
            anchors.update((a + offset, c + offset) for offset in range(b - a) if source[a + offset])
        else:
            changes.append({"kind": tag, "lyrics_words": [a, b], "asr_words": [c, d]})
    diagnostics["mismatches"] = changes
    counts = Counter(tuple(normalize(w) for w in line) for line in lines)
    phrases = []
    offset = 0
    issues = []
    for number, line in enumerate(lines, 1):
        stop = offset + len(line)
        matched = [i for i in range(offset, stop) if i in anchors]
        repeated = counts[tuple(normalize(w) for w in line)] > 1
        phrase = {"text": " ".join(line), "line": number, "repeated": repeated,
                  "coverage": len(matched) / len(line)}
        # Keep uncertain lines in diagnostics, but allow experimental alignment.
        if offset not in anchors or stop - 1 not in anchors or phrase["coverage"] < .6:
            issues.append({"line": number, "reason": "missing_or_uncertain_anchors"})
        else:
            phrase.update(start=float(recognized[anchors[offset]]["start"]),
                          end=float(recognized[anchors[stop - 1]]["end"]))
            if phrase["end"] - phrase["start"] > 20:
                issues.append({"line": number, "reason": "phrase_exceeds_20_seconds"})
            if phrases and "end" in phrases[-1] and phrase["start"] < phrases[-1]["end"]:
                issues.append({"line": number, "reason": "overlapping_phrase_anchors"})
        phrases.append(phrase)
        offset = stop
    diagnostics.update(phrases=phrases, review=issues)
    if issues:
        logger.warning("Неоднозначное сопоставление lyrics с аудио; продолжаем для строк: %s",
                       ", ".join(str(issue["line"]) for issue in issues))
    result = []
    index = 0
    while index < len(phrases):
        phrase = phrases[index]
        if "start" in phrase:
            result.append({key: phrase[key] for key in ("text", "start", "end")})
            index += 1
            continue
        # Align consecutive uncertain lines together, without inventing word times.
        first = index
        while index < len(phrases) and "start" not in phrases[index]:
            index += 1
        start = result[-1]["end"] if result else 0.0
        end = phrases[index]["start"] if index < len(phrases) else float(duration)
        if end <= start:
            logger.warning("Нет доступного интервала между строками; используем всё аудио")
            return [{"text": " ".join(original), "start": 0.0, "end": float(duration)}]
        result.append({"text": " ".join(p["text"] for p in phrases[first:index]),
                       "start": start, "end": end})
    return result
