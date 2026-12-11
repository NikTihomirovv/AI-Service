import asyncio
import json
import unittest
from unittest.mock import Mock, patch

from fastapi import FastAPI

from api.dependencies import get_transcription_service
from api.exception_handlers import audio_transcription_error_handler
from api.routes.transcription import router
from service.exceptions import AudioTranscriptionError
from service.transcription_service import TranscriptionService


class TranscriptionApiTests(unittest.TestCase):
    def request(self, lyrics, client, language=None):
        app = FastAPI()
        app.include_router(router, prefix="/api/v1")
        app.add_exception_handler(AudioTranscriptionError, audio_transcription_error_handler)
        app.dependency_overrides[get_transcription_service] = lambda: client
        boundary = "alignment-test"
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
                'filename="song.wav"\r\nContent-Type: audio/wav\r\n\r\naudio\r\n').encode()
        if lyrics is not None:
            body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"lyrics\""
                     f"\r\n\r\n{lyrics}\r\n").encode()
        if language is not None:
            body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"language\""
                     f"\r\n\r\n{language}\r\n").encode()
        body += f"--{boundary}--\r\n".encode()
        messages = []

        async def run():
            async def receive():
                return {"type": "http.request", "body": body, "more_body": False}

            async def send(message):
                messages.append(message)

            await app({"type": "http", "asgi": {"version": "3.0"},
                       "http_version": "1.1", "method": "POST", "scheme": "http",
                       "path": "/api/v1/audio/transcribe", "raw_path": b"/api/v1/audio/transcribe",
                       "query_string": b"", "root_path": "",
                       "headers": [(b"content-type", f"multipart/form-data; boundary={boundary}".encode())],
                       "server": ("test", 80), "client": ("test", 1)}, receive, send)

        asyncio.run(run())
        return messages[0]["status"], json.loads(b"".join(m.get("body", b"") for m in messages))

    def test_multipart_preserves_lyrics_and_cleans_temp_file(self):
        service = Mock()
        paths = []

        def transcribe(audio_path, lyrics, language=None):
            self.assertEqual(audio_path.read_bytes(), b"audio")
            self.assertEqual(lyrics, "Привет,\nмир! мир!")
            paths.append(audio_path)
            return [{"word": w, "start": i, "end": i + .5}
                    for i, w in enumerate(lyrics.split())]

        service.transcribe.side_effect = transcribe
        status, response = self.request("Привет,\nмир! мир!", service)
        self.assertEqual(status, 200)
        self.assertEqual([w["word"] for w in response["words"]], ["Привет,", "мир!", "мир!"])
        self.assertFalse(paths[0].exists())

    def test_absent_lyrics_remains_none(self):
        service = Mock()
        service.transcribe.return_value = []
        self.assertEqual(self.request(None, service), (200, {"words": []}))
        self.assertIsNone(service.transcribe.call_args.kwargs["lyrics"])

    def test_language_is_forwarded_with_and_without_lyrics(self):
        for lyrics in (None, "Привет"):
            service = Mock()
            service.transcribe.return_value = []
            self.assertEqual(self.request(lyrics, service, language="ru")[0], 200)
            self.assertEqual(service.transcribe.call_args.kwargs["language"], "ru")

    def test_invalid_language_is_rejected_before_transcription(self):
        for language in ("", "RU", "russian", "ru-RU", " "):
            service = Mock()
            with self.subTest(language=language):
                self.assertEqual(self.request("Привет", service, language)[0], 422)
                service.transcribe.assert_not_called()

    def test_empty_lyrics_cannot_fall_back_to_recognition(self):
        factory = Mock(side_effect=AssertionError("ASR must not run"))
        service = TranscriptionService(client_factory=factory, alignment_client=Mock())
        status, response = self.request("", service)
        self.assertEqual(status, 502)
        self.assertEqual(response["error"], "AUDIO_TRANSCRIPTION_ERROR")
        factory.assert_not_called()

    def test_dependency_does_not_load_models(self):
        from api.dependencies import get_alignment_client
        get_alignment_client.cache_clear()
        try:
            with patch("api.dependencies.get_whisper_client") as whisper:
                service = get_transcription_service()
                self.assertIsNone(service.alignment_client.model)
                whisper.assert_not_called()
        finally:
            get_alignment_client.cache_clear()

    def test_config_rejects_unknown_transcription_provider(self):
        from config import loader
        from config.dataclasses import AlignmentConfig
        self.assertIsInstance(loader.load_config().alignment, AlignmentConfig)
        data = {"ollama": {"base_url": "localhost"}, "transcription_provider": "provod"}
        with patch.object(loader.yaml, "safe_load", return_value=data):
            with self.assertRaises(ValueError):
                loader.load_config()


if __name__ == "__main__":
    unittest.main()
