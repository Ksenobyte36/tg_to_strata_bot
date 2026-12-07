"""Менеджер диалогов: история сообщений по chat_id с TTL и per-chat lock."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Session:
    # content может быть str ИЛИ list блоков (мультимодальный OpenAI-формат
    # для изображений: [{"type": "text", ...}, {"type": "image_url", ...}])
    history: list[dict[str, Any]] = field(default_factory=list)
    last_activity: float = field(default_factory=time.monotonic)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class SessionManager:
    def __init__(self, ttl_seconds: float, max_history_messages: int) -> None:
        self._ttl = ttl_seconds
        self._max_history = max_history_messages
        self._sessions: dict[int, Session] = {}

    def _is_expired(self, session: Session, now: float) -> bool:
        return now - session.last_activity >= self._ttl

    async def get(self, chat_id: int) -> Session:
        """Вернуть сессию чата; при истечении TTL — начать заново."""
        now = time.monotonic()
        session = self._sessions.get(chat_id)
        if session is not None and self._is_expired(session, now):
            del self._sessions[chat_id]
            session = None
        if session is None:
            session = Session()
            self._sessions[chat_id] = session
        return session

    async def reset(self, chat_id: int) -> bool:
        """Сбросить историю чата. True — сессия существовала."""
        return self._sessions.pop(chat_id, None) is not None

    async def add_message(self, chat_id: int, role: str, content: Any) -> None:
        session = await self.get(chat_id)
        session.history.append({"role": role, "content": content})
        session.last_activity = time.monotonic()
        # Обрезка: всегда оставляем чётное число сообщений,
        # начиная с роли user, чтобы история была валидной.
        if len(session.history) > self._max_history:
            excess = len(session.history) - self._max_history
            session.history = session.history[excess:]
            while session.history and session.history[0]["role"] != "user":
                session.history.pop(0)

    def cleanup_expired(self) -> int:
        """Удалить истёкшие сессии (вызывается периодически)."""
        now = time.monotonic()
        expired = [
            cid for cid, s in self._sessions.items() if self._is_expired(s, now)
        ]
        for cid in expired:
            del self._sessions[cid]
        return len(expired)

    @property
    def active_count(self) -> int:
        return len(self._sessions)

    def history_size(self, chat_id: int) -> int:
        session = self._sessions.get(chat_id)
        return len(session.history) if session else 0
