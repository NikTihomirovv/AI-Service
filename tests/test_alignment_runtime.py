"""Проверка реального WhisperX без скачивания весов: известные CTC emissions."""
import importlib.util
import tempfile
import unittest
import wave
from pathlib import Path

from config.dataclasses import AlignmentConfig
from service.ai_clients.lyrics_alignment_client import LyricsAlignmentClient


@unittest.skipUnless(importlib.util.find_spec("whisperx"), "WhisperX не установлен; запустите в Docker")
class AlignmentRuntimeTests(unittest.TestCase):
    def test_real_engine_aligns_repeated_words_without_asr(self):
        import torch

        dictionary = {"<pad>": 0, "h": 1, "e": 2, "l": 3, "o": 4, "|": 5}

        class AcousticModel(torch.nn.Module):
            def forward(self, waveform, lengths=None):
                logits = torch.full((1, 100, len(dictionary)), -10.0)
                logits[:, :, 0] = 10.0
                for index, char in enumerate("hello|hello"):
                    begin = 5 + index * 7
                    logits[:, begin:begin + 4, 0] = -10.0
                    logits[:, begin:begin + 4, dictionary[char]] = 10.0
                return logits, None

        client = LyricsAlignmentClient(AlignmentConfig())
        client.model = AcousticModel()
        client.metadata = {"language": "en", "dictionary": dictionary, "type": "torchaudio"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.wav"
            with wave.open(str(path), "wb") as output:
                output.setnchannels(1)
                output.setsampwidth(2)
                output.setframerate(16000)
                output.writeframes(b"\x00\x00" * 32000)
            result = client.transcribe(path, "Hello,\nhello!")
        self.assertEqual([word["word"] for word in result], ["Hello,", "hello!"])
        self.assertLess(result[0]["start"], result[0]["end"])
        self.assertLessEqual(result[0]["end"], result[1]["start"])
        self.assertLessEqual(result[1]["end"], 2.0)
        client.close()
        self.assertIsNone(client.model)


if __name__ == "__main__":
    unittest.main()
