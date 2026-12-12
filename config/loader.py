
import os
import math
import time
from pathlib import Path
from dataclasses import fields

import yaml

from config.dataclasses import (AlignmentConfig, AppConfig, ImageOptimizerConfig, OllamaConfig, PollinationsConfig,
                                ProvodConfig, VideoConfig, WhisperConfig)

CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


def read_tunnel_address(address_file: str) -> str:
    max_age = float(os.getenv("VIDEO_TUNNEL_STATE_MAX_AGE", "0"))
    try:
        with Path(address_file).open(encoding="ascii") as state:
            if max_age and time.time() - os.fstat(state.fileno()).st_mtime > max_age:
                return ""
            return state.read().strip()
    except (OSError, UnicodeError):
        return ""


def load_video_config(data: dict) -> VideoConfig:
    options = data.get("image_optimizer", {})
    optimizer = {}
    for field in fields(ImageOptimizerConfig):
        key = f"VIDEO_IMAGE_OPTIMIZER_{field.name.upper()}"
        value = os.getenv(key, options.get(field.name, field.default))
        if field.name == "enabled":
            flag = str(value).lower()
            if flag not in {"true", "false", "1", "0"}:
                raise ValueError(f"Invalid boolean for {key}")
            optimizer[field.name] = flag in {"true", "1"}
        else:
            optimizer[field.name] = int(value)
    values = {"image_optimizer": ImageOptimizerConfig(**optimizer)}
    for field in fields(VideoConfig):
        if field.name == "image_optimizer":
            continue
        value = os.getenv(f"VIDEO_{field.name.upper()}", data.get(field.name, field.default))
        values[field.name] = type(field.default)(value)
    address_file = os.getenv("VIDEO_PUBLIC_BASE_URL_FILE")
    if address_file:
        values["public_base_url"] = read_tunnel_address(address_file)
    config = VideoConfig(**values)
    for value in (config.image_ttl_seconds, config.max_image_bytes, config.max_video_bytes,
                  config.poll_interval_seconds, config.timeout_seconds, config.processing_timeout_seconds):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Video limits and timeouts must be positive and finite")
    if config.image_ttl_seconds <= config.timeout_seconds:
        raise ValueError("VIDEO_IMAGE_TTL_SECONDS must exceed VIDEO_TIMEOUT_SECONDS")
    if not 0 <= config.duration_container_tolerance_seconds <= 0.1:
        raise ValueError("VIDEO_DURATION_CONTAINER_TOLERANCE_SECONDS must be between 0 and 0.1")
    for name in ("max_source_dimension_deviation", "max_source_aspect_ratio_deviation"):
        if not 0 <= getattr(config, name) < 1:
            raise ValueError(f"VIDEO_{name.upper()} must be at least 0 and less than 1")
    if not config.temporary_directory.strip() or not config.model.strip():
        raise ValueError("Video model and temporary directory must be set")
    return config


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
        video=load_video_config(data.get("video", {})),
    )
