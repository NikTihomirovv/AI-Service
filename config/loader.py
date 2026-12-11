
import os
import math
from pathlib import Path

import yaml

from config.dataclasses import (AlignmentConfig, AppConfig, OllamaConfig, PollinationsConfig,
                                ProvodConfig, WhisperConfig)

CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


def load_config() -> AppConfig:
    """Загружает конфигурацию приложения."""

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    ollama_data = data["ollama"].copy()

    ollama_data["base_url"] = os.getenv(
        "OLLAMA_BASE_URL",
        ollama_data["base_url"],
    )
    
    if data.get("transcription_provider", "whisper") != "whisper":
        raise ValueError("Поддерживается только transcription_provider: whisper")
    alignment = AlignmentConfig(**data.get("alignment", {}))
    if not alignment.language or alignment.device not in {"cpu", "cuda"}:
        raise ValueError("Укажите язык alignment и устройство cpu или cuda")
    if not math.isfinite(alignment.max_duration_seconds) or alignment.max_duration_seconds <= 0:
        raise ValueError("alignment.max_duration_seconds должен быть положительным")

    return AppConfig(
        ollama=OllamaConfig(**ollama_data),
        pollinations=PollinationsConfig(**data["pollinations"]),
        whisper=WhisperConfig(**data["whisper"]),
        image_provider=data["image_provider"],
        text_provider=data["text_provider"],
        provod=ProvodConfig(**data["provod"]),
        transcription_provider=data.get("transcription_provider", "whisper"),
        alignment=alignment,
    )
