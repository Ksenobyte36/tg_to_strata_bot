"""Управление доступом: админы и разрешённые пользователи (json-файл)."""
from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class AccessManager:
    """Хранит списки id. Админы заполняются вручную в файле,
    пользователи добавляются командой /add_user."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self.admins: set[int] = set()
        self.users: set[int] = set()
        self._load()

    # --- persistence -------------------------------------------------------

    def _load(self) -> None:
        if not self._path.exists():
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._save()
            logger.info("Created empty access file %s", self._path)
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.error("Failed to read %s: %s", self._path, exc)
            data = {}
        self.admins = {int(x) for x in data.get("admins", [])}
        self.users = {int(x) for x in data.get("users", [])}

    def _save(self) -> None:
        data = {
            "admins": sorted(self.admins),
            "users": sorted(self.users),
        }
        self._path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    # --- checks ------------------------------------------------------------

    def is_admin(self, user_id: int) -> bool:
        return user_id in self.admins

    def is_allowed(self, user_id: int) -> bool:
        return user_id in self.admins or user_id in self.users

    # --- modifications --------------------------------------------------------

    def add_user(self, user_id: int) -> str:
        """Добавить пользователя. Возвращает статус-сообщение."""
        if user_id in self.admins:
            return "Этот id уже в списке админов."
        if user_id in self.users:
            return "Этот пользователь уже добавлен."
        self.users.add(user_id)
        self._save()
        return f"Пользователь {user_id} добавлен."

    def remove_user(self, user_id: int) -> str:
        """Удалить пользователя. Возвращает статус-сообщение."""
        if user_id in self.admins:
            return "Нельзя удалить админа командой /rem_user."
        if user_id not in self.users:
            return "Этот пользователь не найден в списке."
        self.users.discard(user_id)
        self._save()
        return f"Пользователь {user_id} удалён."

    def describe(self) -> str:
        admins = ", ".join(map(str, sorted(self.admins))) or "—"
        users = ", ".join(map(str, sorted(self.users))) or "—"
        return f"Админы: {admins}\nПользователи: {users}"
