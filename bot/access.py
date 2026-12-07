"""Управление доступом: админы и разрешённые пользователи (json-файл)."""
from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class AccessManager:
    """Хранит списки id и имена. Админы заполняются вручную в файле,
    пользователи добавляются командой /add_user.

    Имена: словарь {id: name}. Заполняются вручную командой /name,
    автоматически из профиля Telegram при каждом сообщении
    (см. update_profile) и используются в запросах к модели.

    Теги: словарь {id: username} (без «@»). Захватываются автоматически
    при сообщениях и обновляются командой /updateTags (get_chat по id).
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self.admins: set[int] = set()
        self.users: set[int] = set()
        self.names: dict[int, str] = {}
        self.tags: dict[int, str] = {}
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
        raw_names = data.get("names", {})
        if isinstance(raw_names, dict):
            try:
                self.names = {int(k): str(v) for k, v in raw_names.items()}
            except (TypeError, ValueError):
                logger.warning("Ignoring malformed 'names' entry in %s", self._path)
                self.names = {}
        raw_tags = data.get("tags", {})
        if isinstance(raw_tags, dict):
            try:
                self.tags = {int(k): str(v) for k, v in raw_tags.items()}
            except (TypeError, ValueError):
                logger.warning("Ignoring malformed 'tags' entry in %s", self._path)
                self.tags = {}

    def _save(self) -> None:
        data = {
            "admins": sorted(self.admins),
            "users": sorted(self.users),
            "names": {str(k): v for k, v in sorted(self.names.items())},
            "tags": {str(k): v for k, v in sorted(self.tags.items())},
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

    def _fmt(self, user_id: int) -> str:
        name = self.names.get(user_id)
        tag = self.tags.get(user_id)
        extra = ", ".join(
            part for part in ((name, f"@{tag}") if tag else (name,)) if part
        )
        return f"{user_id} ({extra})" if extra else str(user_id)

    def describe(self) -> str:
        admins = ", ".join(self._fmt(i) for i in sorted(self.admins)) or "—"
        users = ", ".join(self._fmt(i) for i in sorted(self.users)) or "—"
        return f"Админы: {admins}\nПользователи: {users}"

    # --- names ----------------------------------------------------------------

    def get_name(self, user_id: int) -> str | None:
        return self.names.get(user_id)

    def set_name(self, user_id: int, name: str) -> str:
        """Установить имя вручную (админ-команда /name)."""
        name = name.strip()
        if not name:
            return "Использование: /name <id> <имя>"
        if not self.is_allowed(user_id):
            return f"Пользователь {user_id} не в списках доступа — имя не сохранено."
        self.names[user_id] = name
        self._save()
        return f"Имя для {user_id}: {name}"

    def update_profile(self, user_id: int, name: str | None) -> None:
        """Авто-захват имени из профиля Telegram при сообщении.

        Сохраняет только изменения — файл не трогается без нужды.
        """
        if not name or not name.strip():
            return
        name = name.strip()
        if self.names.get(user_id) == name:
            return
        self.names[user_id] = name
        self._save()
        logger.info("Updated name for user %s: %s", user_id, name)

    # --- tags -----------------------------------------------------------------

    def get_tag(self, user_id: int) -> str | None:
        """username без «@» или None."""
        return self.tags.get(user_id)

    def update_tag(self, user_id: int, tag: str | None) -> bool:
        """Обновить тег. Возвращает True, если значение изменилось.

        Файл не трогается без нужды (идемпотентно при повторных вызовах).
        """
        if not tag:
            return False
        tag = tag.strip().lstrip("@").strip()
        if not tag or self.tags.get(user_id) == tag:
            return False
        self.tags[user_id] = tag
        self._save()
        logger.info("Updated tag for user %s: @%s", user_id, tag)
        return True
