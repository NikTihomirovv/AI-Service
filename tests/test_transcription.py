import math
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from config.dataclasses import AlignmentConfig
from service.ai_clients.lyrics_alignment_client import LyricsAlignmentClient
from service.exceptions import AudioTranscriptionError
from service.transcription_service import TranscriptionService
from service.transcription_validation import validate_words


class TranscriptionTests(unittest.TestCase):
    def test_without_lyrics_uses_only_recognizer(self):
        words = [{"word": "hi", "start": 0.1, "end": 0.5}]
        recognizer = Mock()
        recognizer.transcribe.return_value = words
        aligner = Mock()
        factory = Mock(return_value=recognizer)
        service = TranscriptionService(client_factory=factory, alignment_client=aligner)
        self.assertEqual(service.transcribe(Path("song.wav")), words)
        aligner.transcribe.assert_not_called()
        recognizer.transcribe.assert_called_once_with(audio_path=Path("song.wav"), lyrics=None, language=None)

    def test_lyrics_never_loads_recognizer(self):
        aligner = Mock()
        words = [{"word": w, "start": i, "end": i + .5}
                 for i, w in enumerate(["Привет,", "МИР!", "МИР!"])]
        aligner.transcribe.return_value = words
        factory = Mock(side_effect=AssertionError("ASR must not run"))
        service = TranscriptionService(client_factory=factory, alignment_client=aligner)
        self.assertEqual(service.transcribe(Path("song.wav"), "Привет,\nМИР!  МИР!"), words)
        factory.assert_not_called()

    def test_empty_lyrics_is_error(self):
        for lyrics in ("", " \n\t"):
            with self.subTest(lyrics=lyrics), self.assertRaises(AudioTranscriptionError):
                TranscriptionService(alignment_client=Mock()).transcribe(Path("a"), lyrics)

    def test_changed_deleted_added_reordered_words_rejected(self):
        for actual in (["a"], ["b", "a"], ["A", "b"], ["a", "b", "c"]):
            words = [{"word": w, "start": i, "end": i + .5} for i, w in enumerate(actual)]
            with self.subTest(actual=actual), self.assertRaises(AudioTranscriptionError):
                validate_words(words, expected=["a", "b"])

    def test_invalid_timestamps(self):
        for start, end in ((None, 1), (0, None),
                           (math.nan, 1), (0, math.inf), (True, 2), ("0", 1)):
            with self.subTest(start=start, end=end), self.assertRaises(AudioTranscriptionError):
                validate_words([{"word": "a", "start": start, "end": end}], duration=10)
        with self.assertLogs("service.transcription_validation", level="WARNING"):
            validate_words([{"word": "a", "start": 2, "end": 3},
                            {"word": "b", "start": 1, "end": 2}])

    def test_suspicious_timestamps_are_returned_unchanged(self):
        for start, end in ((-1, 1), (74., 74.), (2, 1), (0, 11)):
            words = [{"word": "a", "start": start, "end": end}]
            with self.subTest(start=start, end=end):
                with self.assertLogs("service.transcription_validation", level="WARNING"):
                    validate_words(words, duration=10)
                client = Mock()
                client.transcribe.return_value = words
                with self.assertLogs("service.transcription_validation", level="WARNING") if start < 0 or start >= end else self.assertLogs("service.transcription_service", level="INFO"):
                    self.assertEqual(TranscriptionService(client=client).transcribe(Path("a")), words)

    def run_alignment(self, output, lyrics="Hello, hello!", duration=4, recognizer_factory=None):
        alignment = types.ModuleType("whisperx.alignment")
        alignment.load_align_model = Mock(return_value=(object(), {}))
        alignment.align = Mock(side_effect=[{"word_segments": words} for words in output]) if output and isinstance(output[0], list) else Mock(return_value={"word_segments": output})
        audio = types.ModuleType("whisperx.audio")
        audio.SAMPLE_RATE = 16000
        audio.load_audio = Mock(return_value=range(int(duration * 16000)))
        modules = {"whisperx": types.ModuleType("whisperx"),
                   "whisperx.alignment": alignment, "whisperx.audio": audio}
        with patch.dict(sys.modules, modules):
            result = LyricsAlignmentClient(AlignmentConfig(), recognizer_factory=recognizer_factory).transcribe(Path("song.wav"), lyrics)
        return result, alignment

    def test_alignment_preserves_text_and_disables_interpolation(self):
        output = [{"word": "Hello,", "start": .1, "end": 1},
                  {"word": "hello!", "start": 2, "end": 3}]
        result, engine = self.run_alignment(output, "Hello,\n\thello!")
        self.assertEqual(result, output)
        self.assertEqual(engine.align.call_args.kwargs["interpolate_method"], "ignore")
        self.assertEqual(engine.align.call_args.args[0][0]["text"], "Hello, hello!")

    def test_two_stage_alignment_receives_phrase_bounds_and_original_text(self):
        recognizer = Mock()
        recognizer.transcribe.return_value = [
            {"word": "hello", "start": 78., "end": 78.4},
            {"word": "again", "start": 172., "end": 172.5},
        ]
        output = [{"word": "Hello!", "start": 78.1, "end": 78.3},
                  {"word": "Again.", "start": 172.1, "end": 172.4}]
        result, engine = self.run_alignment([[{"word": "Hello!", "start": .1, "end": .3}],
                                             [{"word": "Again.", "start": .1, "end": .4}]], "Hello!\nAgain.", duration=180,
                                            recognizer_factory=lambda: recognizer)
        self.assertEqual(result, output)
        self.assertEqual(engine.align.call_count, 2)
        for call, text, start, end in zip(engine.align.call_args_list,
                                         ("Hello!", "Again."), (78., 172.), (78.4, 172.5)):
            fragment = call.args[3]
            self.assertEqual(fragment.start, int(start * 16000))
            self.assertEqual(fragment.stop, int(end * 16000))
            self.assertEqual(call.args[0], [{"text": text, "start": 0.,
                                            "end": len(fragment) / 16000}])
        recognizer.transcribe.assert_called_once_with(Path("song.wav"), language="en")

    def test_two_stage_returns_word_outside_phrase_without_clamping(self):
        recognizer = Mock()
        recognizer.transcribe.return_value = [{"word": "hello", "start": 1., "end": 2.}]
        with self.assertLogs("service.ai_clients.lyrics_alignment_client", level="WARNING"):
            result, _ = self.run_alignment([{"word": "Hello", "start": 0., "end": 2.}], "Hello",
                               recognizer_factory=lambda: recognizer)
        self.assertEqual(result, [{"word": "Hello", "start": 1., "end": 3.}])

    def test_alignment_rejects_partial_or_changed_result(self):
        for output in ([], [{"word": "Hello,", "start": .1, "end": 1}],
                       [{"word": "Hello,"}, {"word": "hello!", "start": 2, "end": 3}]):
            with self.subTest(output=output), self.assertRaises(AudioTranscriptionError):
                self.run_alignment(output)

    def test_alignment_enforces_duration_limit(self):
        with self.assertRaises(AudioTranscriptionError):
            self.run_alignment([], duration=301)

    def test_request_language_switches_model_without_changing_defaults(self):
        alignment = types.ModuleType("whisperx.alignment")
        alignment.load_align_model = Mock(side_effect=lambda **kw: (object(), {}))
        alignment.align = Mock(return_value={"word_segments": [
            {"word": "Hello", "start": .1, "end": .5}]})
        audio = types.ModuleType("whisperx.audio")
        audio.SAMPLE_RATE = 16000
        audio.load_audio = Mock(return_value=range(16000))
        modules = {"whisperx": types.ModuleType("whisperx"),
                   "whisperx.alignment": alignment, "whisperx.audio": audio}
        client = LyricsAlignmentClient(AlignmentConfig(model="english-custom"))
        with patch.dict(sys.modules, modules):
            for language in ("ru", "ru", None):
                client.transcribe(Path("song.wav"), "Hello", language=language)
        calls = alignment.load_align_model.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].kwargs["language_code"], "ru")
        self.assertIsNone(calls[0].kwargs["model_name"])
        self.assertEqual(calls[1].kwargs["language_code"], "en")
        self.assertEqual(calls[1].kwargs["model_name"], "english-custom")
        self.assertEqual(client.config.language, "en")

    def test_service_forwards_language_to_selected_client(self):
        for lyrics in (None, "hello"):
            client = Mock()
            client.transcribe.return_value = [{"word": "hello", "start": .1, "end": .5}]
            service = TranscriptionService(client=client, alignment_client=client)
            service.transcribe(Path("song.wav"), lyrics=lyrics, language="ru")
            self.assertEqual(client.transcribe.call_args.kwargs["language"], "ru")

    def test_whisper_preserves_short_word_interval(self):
        from config.dataclasses import WhisperConfig
        from service.ai_clients.whisper_client import WhisperClient
        client = WhisperClient.__new__(WhisperClient)
        client.config = WhisperConfig("medium", "cpu", "int8", "en", 5)
        client.model = Mock()
        word = types.SimpleNamespace(word=" hi", start=1.001, end=1.004)
        client.model.transcribe.return_value = ([types.SimpleNamespace(words=[word])], None)
        result = client.transcribe(Path("song.wav"))
        validate_words(result)
        self.assertEqual(result, [{"word": "hi", "start": 1.001, "end": 1.004}])

    def test_whisper_request_language_does_not_mutate_config(self):
        from config.dataclasses import WhisperConfig
        from service.ai_clients.whisper_client import WhisperClient
        client = WhisperClient.__new__(WhisperClient)
        client.config = WhisperConfig("medium", "cpu", "int8", "en", 5)
        client.model = Mock()
        client.model.transcribe.return_value = ([], None)
        client.transcribe(Path("song.wav"), language="ru")
        self.assertEqual(client.model.transcribe.call_args.kwargs["language"], "ru")
        client.transcribe(Path("song.wav"))
        self.assertEqual(client.model.transcribe.call_args.kwargs["language"], "en")


if __name__ == "__main__":
    unittest.main()
