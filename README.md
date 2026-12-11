AI-Service
Микросервис на Python + FastAPI для работы с локальными и внешними AI-моделями. Предоставляет REST API для генерации текста и изображений, а также распознавания аудио с пословными таймкодами.
Возможности
- Генерация текста через локальную Ollama (DeepSeek-R1 7B).
- Генерация изображений через Pollinations с возвратом Base64.
- Распознавание речи и вокала через faster-whisper.
- Возврат слов с временными метками start и end.
- Forced alignment переданного lyrics через WhisperX без изменения слов.
- Конфигурация через YAML и переменные окружения.
- Разделение на API, сервисный слой и AI-клиенты с использованием Protocol и Dependency Injection.
- Логирование, обработка ошибок, запуск через Docker Compose.
- Поддержка NVIDIA GPU для Ollama.
Если передан lyrics, используется отдельный forced alignment через WhisperX, без распознавания текста и без отделения вокала. Успешный ответ сохраняет все слова lyrics, их регистр, пунктуацию, порядок и повторения. Если полного результата с корректными метками нет, возвращается ошибка HTTP 502, без частичного результата и без перехода к распознаванию. Интерполяция отсутствующих меток отключена. Это проверка полноты и структуры, а не гарантия акустической точности: модели выравнивания обучены на речи, поэтому пение и инструменты могут привести к неверным, но формально допустимым меткам.

Технологии
- Python 3.12, FastAPI, Pydantic, Uvicorn
- Ollama, DeepSeek-R1 7B
- Pollinations, Requests
- faster-whisper 1.2.1, PyAV 15.1.0
- PyYAML, python-multipart
- Docker, Docker Compose
Архитектура
Client Application
       |
       v
     FastAPI
       |
       +---------------------------+
       |                           |
       v                           v
Generation endpoints       /audio/transcribe
       |                           |
       v                           v
GenerationService         TranscriptionService
       |                           |
       +---------------+           v
       |               |       WhisperClient / LyricsAlignmentClient
       v               v           |
  OllamaClient   PollinationsClient v
       |               |       faster-whisper
       v               v
   Local LLM       Image API
Слои проекта:
- API — маршруты, схемы запросов и ответов, зависимости и обработчики ошибок.
- Service — бизнес-логика и измерение времени выполнения.
- AI Clients — адаптеры конкретных моделей и провайдеров.
- Config — конфигурация приложения.

Транскрибация: без lyrics → WhisperClient → faster-whisper; с lyrics → LyricsAlignmentClient → WhisperX alignment. Оба клиента реализуют существующий AudioTranscriptionClientProtocol и выбираются сервисом через DI. Модели загружаются лениво; запрос с lyrics не загружает Whisper. Запросы alignment сериализуются внутри процесса для ограничения одновременного использования памяти.
Структура проекта
AI-Service/
├── api/
│   ├── dependencies.py
│   ├── exception_handlers.py
│   ├── routes/
│   │   ├── generation.py
│   │   └── transcription.py
│   └── schemas/
│       ├── generation.py
│       └── transcription.py
├── config/
│   ├── config.yaml
│   ├── dataclasses.py
│   ├── loader.py
│   └── logging.py
├── service/
│   ├── ai_clients/
│   │   ├── ai_client_protocols.py
│   │   ├── ollama_client.py
│   │   ├── pollinations_client.py
│   │   ├── whisper_client.py
│   │   └── lyrics_alignment_client.py
│   ├── exceptions.py
│   ├── generation_service.py
│   └── transcription_service.py
├── .env.example
├── .dockerignore
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── main.py
├── requirements.txt
└── README.md
Установка и запуск
Требования
- Docker Desktop и Docker Compose.
- Для работы Ollama с GPU — совместимая NVIDIA GPU, драйверы и настроенный GPU-доступ в Docker/WSL2.
- Доступ в интернет для первой загрузки моделей.
1. Клонирование и настройка
git clone <repository-url>
cd AI-Service
Создайте .env на основе .env.example:
OLLAMA_BASE_URL=http://ollama:11434
Остальные параметры находятся в config/config.yaml.
2. Запуск
docker compose up -d --build
Загрузите модель Ollama при первом запуске:
docker compose exec ollama ollama pull deepseek-r1:7b
Модель Whisper загружается автоматически при первом обращении к эндпоинту транскрипции. Её кэш сохраняется в Docker volume whisper_cache.
3. Проверка
- Swagger UI: http://localhost:8001/docs
- Health check: http://localhost:8001/health
docker compose ps
docker compose logs -f ai-service
Остановка:
docker compose down
API
Генерация текста
POST /api/v1/text/generate
{
  "prompt": "Напиши короткую историю о космосе."
}
Ответ:
{
  "text": "Сгенерированный текст..."
}
Генерация изображения
POST /api/v1/images/generate
{
  "prompt": "Cinematic mountain landscape at sunset",
  "width": 1024,
  "height": 1024
}
Ответ:
{
  "image_base64": "<base64-encoded-image>"
}
Распознавание аудио
POST /api/v1/audio/transcribe

Тип запроса: multipart/form-data.
- file — обязательный аудиофайл.
- lyrics — необязательная строка с полным текстом песни для forced alignment; слова не заменяются и не удаляются.
- language — необязательный двухбуквенный код языка строчными буквами (`ru`, `en`). Имеет приоритет над YAML для этого запроса, как с lyrics, так и без него. Некорректный формат и пустое поле возвращают HTTP 422. При отсутствии поля используются настройки соответствующего режима из YAML.
Пример запроса:
curl -X POST "http://localhost:8001/api/v1/audio/transcribe" \
  -F "file=@vocals.wav" \
  -F "lyrics=Example lyrics for recognition"
Пример ответа:
{
  "words": [
    {"word": "Hello", "start": 1.2, "end": 1.55},
    {"word": "world", "start": 1.55, "end": 2.1}
  ]
}
Без lyrics используется faster-whisper с word_timestamps=True (CPU, int8). При переданном lyrics используются только слова из этой строки. Словом считается непрерывная последовательность непробельных символов, поэтому переносы строк и пробелы не представлены в ответе. Повторы припевов нужно вписать полностью; обозначения вроде [Припев ×2] автоматически не раскрываются. Неподдерживаемые символы, пустой текст, пропущенные слова и отсутствующие метки приводят к HTTP 502, если не удалось выполнить полное выравнивание. Явно переданный пустой lyrics отклоняется, без перехода к распознаванию.

Для текста в UTF-8-файле (PowerShell):
```powershell
curl.exe -X POST "http://localhost:8001/api/v1/audio/transcribe" -F "file=@C:/Music/song.mp3" -F "lyrics=<C:/Music/lyrics.txt" -F "language=ru"
```
Проверка работоспособности
GET /health
{
  "status": "ok"
}
Проверяется доступность FastAPI, но не готовность всех AI-моделей.
Конфигурация
Настройки находятся в config/config.yaml. Пример текущего блока Whisper:
whisper:
  name: "medium"
  device: "cpu"
  compute_type: "int8"
  language: "en"
  beam_size: 5
language: null включает автоматическое определение языка. Для песен на известном языке рекомендуется указывать его явно.

Выбор распознавания и настройки выравнивания:
```yaml
transcription_provider: whisper
alignment:
  language: en # Для русского текста: ru
  device: cpu
  model: null # Стандартная языковая модель WhisperX
  max_duration_seconds: 300
```
Сейчас поддерживается только transcription_provider: whisper; неизвестные значения отклоняются. Это настройка распознавания без lyrics. Наличие lyrics всегда включает alignment. Язык можно передать полем language в каждом запросе. Без него alignment.language и whisper.language задают значения по умолчанию для соответствующих режимов. Для другой модели укажите её совместимое с WhisperX имя в alignment.model; она применяется только для языка alignment.language. При запросе на другом языке выбирается стандартная модель WhisperX для этого языка. Если модель для языка недоступна, возвращается HTTP 502.

WhisperX закреплён на версии 3.8.6; требуется Python 3.10–3.13. Docker использует Python 3.12, CPU-сборку PyTorch, FFmpeg и заранее загруженный NLTK punkt_tab. Для локального запуска установите FFmpeg, requirements.txt и выполните `python -m nltk.downloader punkt_tab`. CUDA требует отдельной сборки PyTorch и настройки контейнера; смены device в штатном CPU-образе недостаточно.

При первом alignment скачивается языковая модель. В памяти хранится одна модель; смена языка переключает её под общей блокировкой, не изменяя настройки других запросов. Повторные запросы на том же языке используют загруженную модель. Английская модель torchaudio кэшируется в /root/.cache/torch, Hugging Face — в существующем whisper_cache. Для torch добавлен отдельный volume alignment_cache. Нужен доступ в интернет при первой загрузке каждого языка.

With lyrics, faster-whisper first recognizes the complete audio with word timestamps and the selected language, without a lyrics prompt. Words are matched monotonically to supplied lines, ignoring punctuation, case and Russian yo/e differences. WhisperX receives each original line with approximate boundaries from its first and last matched ASR words. Missing line edges, coverage below 60%, overlapping lines and phrases longer than 20 seconds are temporarily warnings rather than errors. Consecutive uncertain lines are aligned together in the audio interval between neighboring matched lines (or the audio edges). If no positive interval is available, the entire lyrics are aligned against the full audio. Repeated lines are matched in full-song order. The full-audio limit remains 300 seconds. Word durations are never clamped or stretched. ASR boundaries are approximate and require listening checks.

Gemini 3.5 Transcribe через Provod не подключён: опубликованный профиль не подтверждает word-level timestamps. Новых обращений к Provod для alignment нет; PROVOD_API_KEY остаётся настройкой существующих клиентов генерации.

Пересборка и запуск:
```powershell
docker compose up -d --build ai-service
```

Проверки (без скачивания моделей):
```powershell
python -m unittest discover -s tests -v
```

Для Ollama доступны название модели, URL, параметры генерации и таймауты. OLLAMA_BASE_URL можно переопределить переменной окружения.
Обработка ошибок и логирование
AI-ошибки обрабатываются централизованно. Пример:
{
  "error": "AUDIO_TRANSCRIPTION_ERROR",
  "detail": "Не удалось распознать аудиофайл"
}
Основные HTTP-коды:
- 200 — успешный запрос.
- 422 — ошибка валидации.
- 502 — ошибка AI-клиента.
- 500 — необработанная ошибка сервера.
Просмотр логов:
docker compose logs -f ai-service
Назначение и планы
AI-Service разрабатывается как самостоятельный микросервис для интеграции с другими приложениями:
- VideoMaker — генерация визуальных материалов и синхронизация текста с аудио для lyric video.
- PostGenerator — генерация текста и изображений для социальных сетей.
Планируемые улучшения:
- Проверка качества forced alignment на музыкальных композициях и обработка длинных записей.
- Проверка качества и корректировка проблемных таймкодов.
- Дополнительные AI-провайдеры и оптимизация производительности.
- Актуализация документации и автоматические тесты.
Статус
Версия: 0.1.0 (MVP).

Реализованы генерация текста, генерация изображений, транскрипция аудио и forced alignment предоставленного lyrics с проверкой сохранения всех слов. Качество выравнивания музыкального микса требует проверки на пользовательских записях.


VideoMaker should send full audio and corresponding complete lyrics with `language=ru`, then crop audio and shift timestamps relative to the requested interval after receiving AI-Service results. VideoMaker source is absent from this repository.
