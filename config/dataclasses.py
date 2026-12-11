from dataclasses import dataclass, field


@dataclass(frozen=True)
class OllamaConfig:
    """Настройки клиента Ollama."""

    name: str
    base_url: str
    stream: bool
    temperature: float
    top_p: float
    max_tokens: int
    connect_timeout: int
    read_timeout: int


@dataclass(frozen=True)
class PollinationsConfig:
    """Настройки клиента Pollinations."""

    name: str
    base_url: str
    timeout: int


@dataclass(frozen=True)
class WhisperConfig:
    """Настройки модели распознавания аудио."""

    name: str
    device: str
    compute_type: str
    language: str | None
    beam_size: int


@dataclass(frozen=True)
class ProvodConfig:
    base_url: str
    model: str
    text_model: str


@dataclass(frozen=True)
class AlignmentConfig:
    language: str = "en"
    device: str = "cpu"
    model: str | None = None
    max_duration_seconds: float = 300.0


@dataclass(frozen=True)
class AppConfig:
    ollama: OllamaConfig
    pollinations: PollinationsConfig
    whisper: WhisperConfig
    image_provider: str
    text_provider: str
    provod: ProvodConfig
    transcription_provider: str = "whisper"
    alignment: AlignmentConfig = field(default_factory=AlignmentConfig)

