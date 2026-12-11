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
class VideoConfig:
    public_base_url: str = ""
    temporary_directory: str = "/tmp/ai-service-assets"
    image_ttl_seconds: int = 900
    max_image_bytes: int = 10 * 1024 * 1024
    max_video_bytes: int = 50 * 1024 * 1024
    model: str = "seedance-2.0"
    poll_interval_seconds: float = 5.0
    timeout_seconds: float = 600.0
    duration_container_tolerance_seconds: float = 0.01
    max_source_dimension_deviation: float = 0.05
    max_source_aspect_ratio_deviation: float = 0.03
    processing_timeout_seconds: float = 120.0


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
    video: VideoConfig = field(default_factory=VideoConfig)

