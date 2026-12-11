import unittest

from service.phrase_matching import match_phrases


def words(text, starts):
    return [{"word": word, "start": start, "end": start + .4}
            for word, start in zip(text.split(), starts, strict=True)]


class PhraseMatchingTests(unittest.TestCase):
    def test_instrumental_gap_and_repeated_lines(self):
        report = {}
        result = match_phrases("Моё оружие\nДержи взгляд\nМоё оружие",
                               words("мое оружие держи взгляд мое оружие", [77, 78, 172, 173, 180, 181]),
                               190, report)
        self.assertEqual(result[0], {"text": "Моё оружие", "start": 77., "end": 78.4})
        self.assertEqual(result[1]["start"], 172.)
        self.assertEqual(result[2]["start"], 180.)
        self.assertTrue(report["phrases"][0]["repeated"])
        self.assertEqual(report["review"], [])

    def test_missing_edge_uses_remaining_audio_and_keeps_warning(self):
        report = {}
        with self.assertLogs("service.phrase_matching", level="WARNING"):
            result = match_phrases("Моё оружие\nДержи взгляд", words("мое оружие взгляд", [77, 78, 173]), 180, report)
        self.assertEqual(result[1], {"text": "Держи взгляд", "start": 78.4, "end": 180.})
        self.assertEqual(report["review"][0]["line"], 2)
        self.assertTrue(report["mismatches"])

    def test_internal_mismatch_preserves_original_text(self):
        report = {}
        result = match_phrases("Вот тебе траурный взгляд", words("вот тебе странный взгляд", [1, 2, 3, 4]), 10, report)
        self.assertEqual(result[0]["text"], "Вот тебе траурный взгляд")
        self.assertTrue(report["mismatches"])

    def test_missing_repeated_chorus_continues(self):
        result = match_phrases("Наш припев\nВторой куплет\nНаш припев", words("наш припев второй куплет", [1, 2, 4, 5]), 10, {})
        self.assertEqual(result[-1], {"text": "Наш припев", "start": 5.4, "end": 10.})

    def test_unsplit_long_phrase_requires_review(self):
        result = match_phrases("оружие Держи", words("оружие держи", [78, 172]), 180, {})
        self.assertEqual(result, [{"text": "оружие Держи", "start": 78., "end": 172.4}])

    def test_unmatched_lines_are_grouped_between_known_lines(self):
        result = match_phrases("start\nmissing\nother\nfinish",
                               words("start finish", [1, 8]), 10, {})
        self.assertEqual(result[1], {"text": "missing other", "start": 1.4, "end": 8.})

    def test_no_anchors_uses_full_audio(self):
        result = match_phrases("Hello\nworld", [], 10, {})
        self.assertEqual(result, [{"text": "Hello world", "start": 0., "end": 10.}])


if __name__ == "__main__":
    unittest.main()
