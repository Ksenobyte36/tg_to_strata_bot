"""Загрузка конфигурации из .env."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Config:
    bot_token: str
    strata_api_url: str
    strata_api_key: str
    strata_model: str
    session_ttl_minutes: int
    max_history_messages: int
    strata_timeout: int
    stream_update_interval: float
    use_rich_messages: bool = True
    max_file_size_mb: int = 20  # жёсткий лимит Telegram Bot API на скачивание
    max_file_text_chars: int = 150_000  # сколько текста файла отправлять модели
    max_message_age_seconds: int = 300  # игнорировать сообщения старше (сек)
    max_context_tokens: int = 131_072  # контекстное окно модели (tokens)


def load_config() -> Config:
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")

    bot_token = os.getenv("BOT_TOKEN", "").strip()
    if not bot_token:
        raise RuntimeError(
            "BOT_TOKEN не задан. Скопируйте .env.example в .env и заполните токен."
        )

    api_key = os.getenv("STRATA_API_KEY", "").strip()
    non_ascii = [(i, ch) for i, ch in enumerate(api_key) if ord(ch) > 127]
    if non_ascii:
        pos, ch = non_ascii[0]
        raise RuntimeError(
            f"STRATA_API_KEY содержит не-ASCII символ {ch!r} (U+{ord(ch):04X}) "
            f"на позиции {pos + 1}. Вероятно, символ повреждён при копировании — "
            "перевытащите ключ из источника (только латиница/цифры)."
        )
    if not api_key or api_key == "YOUR_API_KEY":
        raise RuntimeError(
            "STRATA_API_KEY не задан. Укажите ключ в .env "
            "(в файле 'strata API curl.txt' он указан как YOUR_API_KEY)."
        )

    return Config(
        bot_token=bot_token,
        strata_api_url=os.getenv(
            "STRATA_API_URL", "http://127.0.0.1:47831/v1/chat/completions"
        ).strip(),
        strata_api_key=api_key,
        strata_model=os.getenv("STRATA_MODEL", "qwen4-35b-a3b-ud-q4_k_xl").strip(),
        session_ttl_minutes=int(os.getenv("SESSION_TTL_MINUTES", "60")),
        max_history_messages=int(os.getenv("MAX_HISTORY_MESSAGES", "40")),
        strata_timeout=int(os.getenv("STRATA_TIMEOUT", "300")),
        stream_update_interval=float(os.getenv("STREAM_UPDATE_INTERVAL", "1")),
        use_rich_messages=os.getenv("USE_RICH_MESSAGES", "1").strip().lower()
        in ("1", "true", "yes"),
        max_file_size_mb=int(os.getenv("MAX_FILE_SIZE_MB", "20")),
        max_file_text_chars=int(os.getenv("MAX_FILE_TEXT_CHARS", "150000")),
        max_message_age_seconds=int(os.getenv("MAX_MESSAGE_AGE_SECONDS", "300")),
        max_context_tokens=int(os.getenv("MAX_CONTEXT_TOKENS", "131072")),
    )
