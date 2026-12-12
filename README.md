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

## Анимация изображения через Provod AI

`POST /api/v1/images/animate` принимает пять обязательных полей `multipart/form-data`: `file` (изображение), `prompt` (описание анимации), `width` и `height` (положительные целые числа в пикселях), `duration` (положительное целое число в секундах). Необязательное поле `generate_audio` принимает `true` или `false`, по умолчанию `false`. Запрос ждёт завершения генерации и возвращает JSON `{"video_base64":"..."}`. Поддерживаются статичные JPEG, PNG и WebP от 300×300 пикселей, до 25 мегапикселей. По умолчанию исходник ограничен 10 МиБ, видео — 50 МиБ до кодирования в Base64.

После проверки исходника и параметров модели сервис учитывает EXIF-ориентацию и подгоняет первый кадр под `width` и `height`. Изображение масштабируется пропорционально с фильтром LANCZOS и обрезается по центру без полей. При разных пропорциях часть краёв теряется. Изменённый кадр передаётся оптимизатору как PNG с сохранением прозрачности. При совпадении размеров и правильной ориентации нормализация пропускается.

В разделе `video.image_optimizer` файла `config/config.yaml` по умолчанию включено сжатие (`enabled: true`). До `target_size_kb` (200 КиБ) нормализованный кадр остаётся без изменений. Для более крупных файлов сервис кодирует WebP с сохранением прозрачности. Качество снижается от `initial_quality` (90) до `min_quality` (65) с шагом `quality_step` (5) до достижения цели. Сервис выбирает меньший файл. Превышение `max_size_kb` (300 КиБ) после оптимизации даёт HTTP 413 до создания задачи. При `enabled: false` нормализация и проверка итоговых размеров перед публикацией по-прежнему выполняются. Переменные `VIDEO_IMAGE_OPTIMIZER_*` перечислены в `.env.example`.

В локальный `tmpfs` контейнера попадает только итоговый файл. Provod получает HTTPS-ссылку на `GET /api/v1/assets/temporary/{token}`, где случайный токен с расширением файла служит ключом доступа на время задачи. Ссылку можно использовать несколько раз. Сервис удаляет файл после завершения или ошибки, а фоновая задача проверяет просроченные файлы каждые 30 секунд. Ответы выдачи содержат `Cache-Control: no-store`.

Клиент сверяет точный размер, длительность и поддержку первого кадра по `GET /v1/videos/models`. Для допустимого размера он передаёт Provod соответствующие `resolution` и `aspect_ratio`, а также запрошенную `duration`. При неподдерживаемых параметрах API возвращает `422` до создания платной задачи. Затем клиент создаёт одну задачу, опрашивает статус и скачивает результат по авторизованному API. [Модель Seedance 2.0](https://provod.ai/ru/models/bytedance/seedance-2.0) · [Параметры запроса](https://provod.ai/ru/docs/video-generation) · [Каталог и возможности моделей](https://provod.ai/ru/docs/videos) · [Статусы и скачивание](https://provod.ai/en/docs/video-jobs)

Размеры ниже получены из каталога `seedance-2.0`. Для каждого уровня каталог указывает длительности от 4 до 15 секунд с шагом в одну секунду. При каждом запросе сервис сверяется с текущим каталогом.

| Уровень | Размеры (ширина × высота, пиксели) |
| --- | --- |
| 480p | 480×480, 480×640, 480×854, 640×480, 854×480, 1120×480 |
| 720p | 720×720, 720×960, 720×1280, 720×1680, 960×720, 1280×720, 1680×720 |
| 1080p | 1080×1080, 1080×1440, 1080×1920, 1440×1080, 1920×1080, 2520×1080 |
| 4K | 2160×2160, 2160×2880, 2160×3840, 2880×2160, 3840×2160, 5040×2160 |

После скачивания сервис проверяет контейнер и декодирует видео. Если исходные размеры отличаются не более чем на `VIDEO_MAX_SOURCE_DIMENSION_DEVIATION` по каждой оси (5% по умолчанию), а пропорции отличаются не более чем на `VIDEO_MAX_SOURCE_ASPECT_RATIO_DEVIATION` (3%), FFmpeg пропорционально масштабирует кадр до заполнения целевого прямоугольника и обрезает его по центру. Сервис сверяет итоговый размер, число кадров, FPS и длительность. Допуск по длительности равен одному кадру плюс `VIDEO_DURATION_CONTAINER_TOLERANCE_SECONDS` (0,01 с). Существенное расхождение или повреждение видео возвращает `502`. Если размеры и звук уже соответствуют запросу, возвращаются исходные байты. При одном лишь удалении звука видеопоток копируется без перекодирования. Локальная обработка FFmpeg ограничена `VIDEO_PROCESSING_TIMEOUT_SECONDS` (120 с).

Для Seedance 2.0 клиент передаёт Provod документированный булев флаг `generate_audio` в теле `POST /v1/videos`. При `true` сервис сохраняет полученные аудиодорожки без перекодирования и возвращает `502`, если провайдер не прислал ни одной. При `false` сервис запрашивает отключение звука и удаляет дорожки локально, если провайдер их всё же вернул. Для модели без поддержки управления звуком запрос с `true` возвращает `422` до создания задачи, а при `false` применяется локальное удаление. По документации Provod для Seedance отключение звука не меняет ставку токена. Итоговое списание смотрите в истории баланса. [Параметры Видео API](https://provod.ai/ru/api/video) · [Звук и тарифы Seedance](https://provod.ai/ru/models/seedance) · [Стоимость и баланс](https://provod.ai/ru/docs/videos)

Настройки `video` в `config/config.yaml` переопределяются переменными `VIDEO_*` из `.env.example`. `VIDEO_IMAGE_TTL_SECONDS` должен превышать `VIDEO_TIMEOUT_SECONDS` (по умолчанию 900 и 600 секунд). При переопределении `VIDEO_TEMPORARY_DIRECTORY` укажите каталог внутри `/tmp/ai-service-assets` или настройте отдельное монтирование `tmpfs` для нового пути. Клиенту, вызывающему API, нужен таймаут с запасом относительно `VIDEO_TIMEOUT_SECONDS`. Таймаут AI-Service завершает ожидание и удаляет исходник. Задача на стороне Provod может продолжиться.

### Локальная разработка с localhost.run

Запустите AI-Service, защищённый nginx и SSH-коннектор одной командой.

```powershell
docker compose -f docker-compose.yml -f docker-compose.localhost-run.yml --profile localhost-run up -d --build
docker compose -f docker-compose.yml -f docker-compose.localhost-run.yml --profile localhost-run logs -f localhost-run
```

Коннектор подключается по SSH к localhost.run, сверяет опубликованный отпечаток ключа сервера и перенаправляет запросы только на `temporary-assets:8080`. Публичный HTTPS-адрес появляется в логах как `VIDEO_PUBLIC_BASE_URL=...` и атомарно записывается в общий том. API перечитывает адрес при каждом запросе анимации. В этом режиме `VIDEO_PUBLIC_BASE_URL_FILE` имеет приоритет над статическим `VIDEO_PUBLIC_BASE_URL` из `.env`. [HTTP-туннели localhost.run](https://localhost.run/docs/http-tunnels) · [Ключ SSH-сервера](https://localhost.run/docs/security)

После разрыва SSH коннектор удаляет адрес и через 5 секунд повторяет подключение. Домен может смениться и без разрыва SSH. Коннектор обновляет время файла каждые 5 секунд. В профиле localhost.run API игнорирует файл старше 20 секунд и ждёт действительный HTTPS-адрес до 25 секунд. Статический адрес из `.env` при этом не используется.

Перед созданием задачи Provod сервис скачивает временный файл по HTTPS без перенаправлений и проверяет MIME-тип и точное совпадение байтов. При смене адреса загрузка начинается заново. На проверку отводится до 180 секунд и до четырёх GET в пределах общего таймаута генерации. Ошибка проверки даёт `503` без создания задачи. POST отправляется один раз. При потере ответа задача уже может быть оплачена. Перед ручным повтором проверьте её состояние у провайдера.

На [бесплатном тарифе localhost.run](https://localhost.run/docs/free-tier) пропускная способность общая. Загрузка крупных файлов может превышать лимит проверки. После отправки задачи провайдеру всё ещё нужна исходная ссылка, и смена домена может нарушить загрузку. Для длительных серий используйте стабильный HTTPS-адрес.

Для остановки локального профиля используйте те же параметры `-f` и `--profile localhost-run` с командой `stop`. Для Cloudflare запускайте базовый `docker-compose.yml` с одним из профилей ниже и задавайте статический HTTPS-адрес в `.env`.

### Постоянный Cloudflare Tunnel

1. Создайте удалённо управляемый Cloudflare Tunnel в панели Cloudflare One и получите токен коннектора. Для постоянного адреса потребуется домен в Cloudflare. [Настройка Cloudflare Tunnel](https://developers.cloudflare.com/tunnel/get-started/)
2. Добавьте публичный hostname, например `assets.example.com`, с origin `http://temporary-assets:8080`. Разрешите анонимный GET по этому hostname, чтобы Provod мог обратиться к файлу по токену. Если на hostname настроены правила кеширования Cloudflare, примените bypass cache для `/api/v1/assets/temporary/*`.
3. Заполните локальный `.env` по `.env.example`. Укажите `CLOUDFLARE_TUNNEL_TOKEN`, `VIDEO_PUBLIC_BASE_URL=https://assets.example.com` и `PROVOD_API_KEY`. В `VIDEO_PUBLIC_BASE_URL` указывается только HTTPS origin.
4. Запустите сервисы и убедитесь, что коннектор подключился.

   ```powershell
   docker compose --profile tunnel up -d --build
   docker compose logs cloudflared
   ```

5. Проверьте публичный адрес. Запросы к `/health`, `/docs`, `/openapi.json` и к неизвестному токену должны вернуть 404. Прокси пропускает только GET с 64-символьным токеном в пути временного изображения. Клиентские запросы анимации направляйте на обычный адрес API.

### Quick Tunnel для локальной разработки

1. Запустите профиль Quick Tunnel и скопируйте HTTPS-адрес `*.trycloudflare.com` из логов. [Документация Quick Tunnel](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)

   ```powershell
   docker compose --profile tunnel-quick up -d --build
   docker compose logs cloudflared-quick
   ```

2. Запишите адрес в `VIDEO_PUBLIC_BASE_URL` и укажите `PROVOD_API_KEY` в локальном `.env`. Пересоздайте только API, чтобы сохранить работающий туннель и его адрес.

   ```powershell
   docker compose --profile tunnel-quick up -d --no-deps --force-recreate ai-service
   ```

3. После перезапуска Quick Tunnel проверьте адрес в логах и при необходимости обновите `.env`. Для запуска AI-Service без туннеля используйте `docker compose up -d --build`. Если `VIDEO_PUBLIC_BASE_URL` пуст, запрос анимации вернёт 503 с именем требуемой переменной.

Если адрес выдан, но возвращает `530`, проверьте в логах `cloudflared-quick` регистрацию соединения с Cloudflare. Коннектору нужен исходящий доступ к Cloudflare Tunnel на порту 7844 по UDP для QUIC или по TCP для HTTP/2. [Диагностика подключения Cloudflare Tunnel](https://developers.cloudflare.com/tunnel/troubleshooting/)

При `530` с внутренним кодом `1033` запустите `cloudflared tunnel diag` на хосте и проверьте результаты `DNS Resolution`, `UDP Connectivity` и `TCP Connectivity` в логах контейнера. Выданный Quick Tunnel URL и доступность API Cloudflare на порту 443 сами по себе не подтверждают соединение с edge. Если UDP недоступен, для отдельной пробы задайте `--protocol http2`. Если TLS на TCP 7844 тоже обрывается, проверьте маршрут и политику VPN или прокси для обоих регионов Cloudflare. [Предварительные проверки](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/troubleshoot-tunnels/connectivity-prechecks/) · [Ошибка 1033](https://developers.cloudflare.com/support/troubleshooting/http-status-codes/cloudflare-1xxx-errors/error-1033/)

Для временного резервного HTTPS-адреса можно использовать localhost.run через SSH с перенаправлением на `temporary-assets:8080` из сети `tunnel_egress`. Сверьте ключ SSH-сервера с опубликованным отпечатком и проверьте, что через новый адрес выдаётся только тестовый временный файл, а служебные маршруты и удалённый токен возвращают 404. Бесплатный адрес localhost.run может меняться. [HTTP-туннели localhost.run](https://localhost.run/docs/http-tunnels) · [Проверка ключа SSH](https://localhost.run/docs/security)

Сборка Docker устанавливает CTranslate2 4.9.0 из колеса PyPI для Python 3.12. Файл `requirements-ctranslate2-docker.txt` фиксирует версию и SHA-256 для Linux amd64 и arm64. При обновлении версии обновляйте оба хеша из метаданных соответствующего релиза PyPI.

### Примеры запросов

```powershell
# Вертикальное видео
curl.exe --fail-with-body "http://localhost:8001/api/v1/images/animate" -F "file=@portrait.png" -F "prompt=Камера плавно поднимается" -F "width=720" -F "height=1280" -F "duration=5" -F "generate_audio=true" -o vertical.json

# Горизонтальное видео
curl.exe --fail-with-body "http://localhost:8001/api/v1/images/animate" -F "file=@landscape.png" -F "prompt=Камера медленно приближается" -F "width=1280" -F "height=720" -F "duration=6" -o horizontal.json

$result = Get-Content -Raw horizontal.json | ConvertFrom-Json
[IO.File]::WriteAllBytes((Join-Path $PWD "animation.mp4"), [Convert]::FromBase64String($result.video_base64))
```

Каждый запрос из примеров создаёт платную задачу Provod. Для локальной проверки с подставными ответами и тестовыми видео запустите `python -m pytest -q tests/test_animation_api.py tests/test_video_processing.py`.
