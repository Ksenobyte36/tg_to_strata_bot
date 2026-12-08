"""Обработчики команд и сообщений."""
from __future__ import annotations

import asyncio
import base64
import logging
import os
import re
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from aiogram import F, Router
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.filters import Command, CommandStart, CommandObject
from aiogram.methods import SendRichMessage
from aiogram.types import BufferedInputFile, InputRichMessage, Message

from .access import AccessManager
from .config import Config
from .formatting import to_telegram_html
from .sessions import SessionManager
from .strata_client import StrataClient, StrataError, StrataUnavailable

logger = logging.getLogger(__name__)


def _display_name(user) -> str | None:
    """Отображаемое имя из профиля Telegram: full name или username."""
    name = getattr(user, "full_name", None)
    if name and name.strip():
        return name.strip()
    username = getattr(user, "username", None)
    if username:
        return f"@{username}"
    return None


def _forward_note(message: Message) -> str | None:
    """Пометка о пересылке: автор оригинала и его дата.

    None, если сообщение не переслано. Используется, чтобы модель знала,
    что текст пришёл не от собеседника, а из другого чата/от другого лица.
    """
    from aiogram.types import (
        MessageOriginChannel,
        MessageOriginChat,
        MessageOriginHiddenUser,
        MessageOriginUser,
    )

    origin = message.forward_origin
    if origin is None:
        return None

    sender: str | None = None
    # author_signature есть только у пересылок от имени чата/канала
    signature: str | None = getattr(origin, "author_signature", None)
    if isinstance(origin, MessageOriginUser) and origin.sender_user is not None:
        sender = _display_name(origin.sender_user)
    elif isinstance(origin, MessageOriginHiddenUser):
        sender = origin.sender_user_name
    elif isinstance(origin, MessageOriginChat) and origin.sender_chat is not None:
        chat = origin.sender_chat
        sender = chat.title or (f"@{chat.username}" if chat.username else None)
    elif isinstance(origin, MessageOriginChannel):
        chat = origin.chat
        sender = (
            chat.title
            if chat is not None and chat.title
            else (f"@{chat.username}" if chat is not None and chat.username else None)
        ) or origin.author_signature

    date = getattr(origin, "date", None)
    date_str = date.strftime("%Y-%m-%d %H:%M") if date else ""
    sig = f", подпись: «{signature.strip()}»" if signature and signature.strip() else ""

    if sender and date_str:
        return f"(Сообщение переслано от: {sender}, исходное от {date_str} UTC{sig}.)"
    if sender:
        return f"(Сообщение переслано от: {sender}{sig}.)"
    if date_str:
        return f"(Пересланное сообщение, исходное от {date_str} UTC{sig}.)"
    if sig:
        return f"(Пересланное сообщение{sig}.)"
    return "(Пересланное сообщение.)"


def _prepend_forward_note(content: Any, note: str | None) -> Any:
    """Добавить пометку о пересылке к контенту запроса модели.

    content может быть строкой или list блоков OpenAI-формата (изображения).
    """
    if not note:
        return content
    if isinstance(content, list):
        return [{"type": "text", "text": note}, *content]
    return f"{note}\n\n{content}"


def split_text(text: str, limit: int) -> list[str]:
    """Разбить текст на куски <= limit символов, по границам абзацев/строк."""
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    remaining = text
    while len(remaining) > limit:
        cut = remaining.rfind("\n\n", 0, limit)
        if cut == -1:
            cut = remaining.rfind("\n", 0, limit)
        if cut == -1:
            cut = limit
        chunks.append(remaining[:cut].rstrip())
        remaining = remaining[cut:].lstrip("\n")
    if remaining:
        chunks.append(remaining)
    return [c for c in chunks if c]


# Блок файла в ответе модели: ```file:имя.расширение\n<содержимое>\n```
# (закрывающие ``` могут не быть, если ответ оборвался на стриминге)
_FILE_BLOCK_RE = re.compile(
    r"```file:([^\s`\n]+)[ \t]*\n([\s\S]*?)(?:```|(?=\Z))"
)
# При стриминге открывающую строку показываем как «📎 имя» —
# сырые ``` не мелькают в заглушке
_STREAM_FILE_OPEN_RE = re.compile(r"```file:([^\s`\n]+)[ \t]*\n")

# Блок запроса чтения файла: ```read:100-300``` (end может быть опущен,
# закрывающие ``` могут не быть, если ответ оборвался на стриминге)
_READ_BLOCK_RE = re.compile(
    r"```read:[ \t]*(\d+)(?:[ \t]*-[ \t]*(\d+))?[ \t]*\n?[ \t]*(?:```|\Z)"
)
# При стриминге запрос чтения показываем как «📖 read:100-300»
_STREAM_READ_OPEN_RE = re.compile(
    r"```read:[ \t]*(\d+(?:[ \t]*-[ \t]*\d+)?)[ \t]*\n"
)

# Лимиты агентского цикла чтения больших файлов
MAX_READ_BLOCK_LINES = 300  # максимум строк за один блок read
MAX_READ_BLOCKS_PER_TURN = 3  # максимум блоков read в одном ответе модели
MAX_FILE_READ_ITERATIONS = 10  # максимум раундов «запрос чтения → выдача строк"

# Бюджет контекстного окна: Strata НЕ обрезает запросы сама (requests are
# never truncated) — при переполнении возвращает 400. Поэтому перед каждым
# запросом бот сам оценивает токены и выбрасывает старые сообщения истории.
_CONTEXT_RESERVE_TOKENS = 8192  # запас на ответ модели
_IMAGE_TOKEN_ESTIMATE = 1024  # грубая цена одного изображения (визуальный энкодер)
_MESSAGE_OVERHEAD_TOKENS = 8  # накладные расходы сообщения (роль, обрамление)


def estimate_message_tokens(message: dict[str, Any]) -> int:
    """Грубая оценка стоимости сообщения в токенах.

    Токенизатор модели неизвестен, поэтому оценка намеренно пессимистична:
    ~2 символа на токен (кириллица у Qwen ≈ 2–3 chars/token, английский —
    больше, т.е. в худшем случае реальное значение будет меньше оценки).
    Изображения считаются по фиксированной ставке (base64 не декодируется).
    """
    content = message.get("content")
    if isinstance(content, list):
        total = 0
        for block in content:
            if not isinstance(block, dict):
                total += len(str(block)) // 2
            elif block.get("type") == "image_url":
                total += _IMAGE_TOKEN_ESTIMATE
            else:
                total += len(str(block.get("text", ""))) // 2
        return total + _MESSAGE_OVERHEAD_TOKENS
    return len(str(content or "")) // 2 + _MESSAGE_OVERHEAD_TOKENS


def trim_history_to_budget(
    history: list[dict[str, Any]], budget: int
) -> list[dict[str, Any]]:
    """Выбросить старые сообщения, пока оценка не влезет в бюджет токенов.

    Последнее сообщение (текущий запрос) сохраняется всегда; начало истории
    после обрезки — сообщение user (валидность запроса к модели).
    """
    if budget <= 0:
        return history[-1:] if history else history
    total = sum(estimate_message_tokens(m) for m in history)
    if total <= budget:
        return history
    trimmed = list(history)
    while len(trimmed) > 1 and total > budget:
        total -= estimate_message_tokens(trimmed.pop(0))
    # после обрезки начало может остаться не-user — убираем и это
    while len(trimmed) > 1 and trimmed[0].get("role") != "user":
        total -= estimate_message_tokens(trimmed.pop(0))
    if len(trimmed) == 1 and estimate_message_tokens(trimmed[0]) > budget:
        logger.warning(
            "Single message (~%d tokens est.) exceeds context budget %s "
            "— отправляем как есть, модель может ответить ошибкой",
            estimate_message_tokens(trimmed[0]), budget,
        )
    return trimmed


def extract_read_blocks(text: str) -> list[tuple[int, int | None]]:
    """Запрошенные блоки ```read:start-end``` из ответа модели."""
    return [
        (int(m.group(1)), int(m.group(2)) if m.group(2) else None)
        for m in _READ_BLOCK_RE.finditer(text)
    ]


def _read_file_lines(path: str, start: int, end: int | None) -> str:
    """Кусок временного файла с полным текстом: строки start-end с номерами.

    Жёстко ограничивает размер блока MAX_READ_BLOCK_LINES строками.
    """
    if start < 1:
        start = 1
    if end is None or end < start:
        end = start + MAX_READ_BLOCK_LINES - 1
    end = min(end, start + MAX_READ_BLOCK_LINES - 1)
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.readlines()
    except OSError:
        logger.exception("Failed to read temp file %s", path)
        return f"[строки {start}-{end}: не удалось прочитать файл]"
    total = len(lines)
    if start > total:
        return (
            f"[запрошены строки {start}-{end}, но во временном файле "
            f"всего {total} строк — читать нечего]"
        )
    end = min(end, total)
    body = "".join(f"{i}: {lines[i - 1]}" for i in range(start, end + 1))
    result = f"Строки {start}-{end} (всего в файле {total}):\n{body}"
    if end < total:
        result += f"\n[продолжение: строки {end + 1}-{total}]"
    return result


def _save_text_for_reads(text: str) -> str:
    """Сохранить полный текст файла во временный файл; вернуть путь."""
    d = Path(tempfile.gettempdir()) / "tg_to_strata_files"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{uuid.uuid4().hex}.txt"
    path.write_text(text, encoding="utf-8")
    logger.info("Saved full file text for chunked reads: %s", path)
    return str(path)


def _build_line_map(text: str) -> str:
    """Структура извлечённого xlsx-текста: диапазоны строк по листам.

    Пустая строка, если листы не определяются (обычный текст).
    """
    lines = text.split("\n")
    sections: list[tuple[str, int, int]] = []
    cur_title: str | None = None
    cur_start = 0
    for i, ln in enumerate(lines, 1):
        if ln.startswith("Лист «"):
            if cur_title is not None:
                sections.append((cur_title, cur_start, i - 1))
            cur_title, cur_start = ln, i
    if cur_title is not None:
        sections.append((cur_title, cur_start, len(lines)))
    if not sections:
        return ""
    out = ["Структура файла (диапазоны строк по листам):"]
    for title, s, e in sections:
        out.append(f"  {title} — строки {s}-{e}")
    return "\n".join(out) + "\n"


# Инструкция модели: как запрашивать куски большого файла
_READ_PROTOCOL_NOTE = (
    "⚠️ Файл большой: {total_chars} символов / {total_lines} строк. "
    "В это сообщение включено только начало (первые {shown} символов).\n"
    "Полный текст сохранён во временном файле: {path}\n"
    "{map}\n"
    "Чтобы прочитать нужные строки, отправь блок строго такого вида:\n"
    "```read:100-300\n"
    "```\n"
    "где 100-300 — диапазон строк файла (нумерация с 1). За один блок — "
    "не более 300 строк, не более 3 блоков в одном ответе. Бот пришлёт "
    "запрошенные строки следующим сообщением.\n"
    "Когда данных для ответа хватит — ответь пользователю БЕЗ блоков read."
)


def extract_file_blocks(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Разделить ответ модели на текст и файлы.

    Возвращает (текст без блоков файлов, [(имя, содержимое), ...]).
    """
    files: list[tuple[str, str]] = []

    def _repl(m: re.Match) -> str:
        files.append((m.group(1), m.group(2).rstrip("\n")))
        return "\n"

    result = _FILE_BLOCK_RE.sub(_repl, text)
    return result.strip(), files


# Системная инструкция: как модель должна отдавать файлы
_FILE_PROTOCOL_NOTE = (
    "Если пользователь просит создать файл (CSV, JSON, TXT, MD, код и т.п.), "
    "упакуй полное содержимое файла в отдельный блок строго такого вида:\n"
    "```file:имя_файла.расширение\n"
    "<содержимое файла>\n"
    "```\n"
    "Бот отправит такие блоки пользователю отдельными документами. "
    "Не дублируй содержимое файла в тексте ответа — вместо этого кратко "
    "опиши, что в файле. Имя файла без пробелов и путей, "
    "только расширение из поддерживаемых форматов."
)

_TEXT_ENCODINGS = ("utf-8", "utf-8-sig", "cp1251", "cp866")


def _extract_pdf_text(data: bytes) -> str | None:
    """Текст из PDF (pypdf). None — если файл не читается."""
    import io

    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            return None
        parts = []
        for page in reader.pages:
            try:
                parts.append(page.extract_text() or "")
            except Exception:
                # одна сломанная страница не топит весь документ
                continue
        return "\n\n".join(p for p in parts if p.strip())
    except (PdfReadError, OSError, ValueError):
        logger.exception("PDF extraction failed")
        return None


def _extract_docx_text(data: bytes) -> str | None:
    """Текст из DOCX (python-docx): абзацы + таблицы. None — если не читается."""
    import io

    try:
        from docx import Document
    except ImportError:
        logger.error("python-docx не установлен")
        return None

    try:
        doc = Document(io.BytesIO(data))
    except Exception:
        logger.exception("DOCX extraction failed")
        return None

    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    return "\n".join(parts)


def _extract_xlsx_text(data: bytes) -> str | None:
    """Текст из XLSX/XLSM (openpyxl): по листам, строки через " | ".
    None — если файл не читается."""
    import io

    try:
        from openpyxl import load_workbook
    except ImportError:
        logger.error("openpyxl не установлен")
        return None

    try:
        wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except Exception:
        logger.exception("XLSX extraction failed")
        return None

    parts: list[str] = []
    try:
        for sheet in wb.worksheets:
            lines: list[str] = []
            try:
                for row in sheet.iter_rows(values_only=True):
                    # Переводы строк внутри ячеек заменяем пробелами:
                    # иначе одна логическая строка таблицы «расползается»
                    # на несколько физических строк и модель видит битую/обрезанную
                    # таблицу вместо цельных данных.
                    cells = [
                        "" if c is None
                        else re.sub(r"\s*\n\s*", " ", str(c))
                        for c in row
                    ]
                    while cells and not cells[-1].strip():
                        cells.pop()
                    if any(cells):
                        lines.append(" | ".join(cells))
            except Exception:
                # один сломанный лист не топит весь файл
                logger.exception("Sheet %r failed, skipping", sheet.title)
                continue
            if lines:
                parts.append(f"Лист «{sheet.title}»:\n" + "\n".join(lines))
    finally:
        wb.close()
    return "\n\n".join(parts)


async def _download_with_retry(bot, file_id: str, attempts: int = 2) -> bytes | None:
    """Скачать файл из Telegram по file_id.

    ВАЖНО: в актуальном aiogram download_file() принимает file_path
    из объекта File, а не file_id — сначала обязателен get_file().
    При 404 повторяем со свежим get_file() (путь мог «протухнуть»).
    """
    from aiogram.exceptions import TelegramNotFound

    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            tg_file = await bot.get_file(file_id)
            buf = await bot.download_file(tg_file.file_path)
            return buf.read()
        except TelegramNotFound as exc:
            last_exc = exc
            logger.warning(
                "File 404 (attempt %s/%s), file_id=%s…",
                attempt + 1, attempts, file_id[:24],
            )
            if attempt + 1 < attempts:
                await asyncio.sleep(0.5)
        except Exception:
            logger.exception("File download failed, file_id=%s…", file_id[:24])
            return None
    logger.error("File download failed after %s attempts: %s", attempts, last_exc)
    return None


def _decode_text(data: bytes) -> str | None:
    """Попробовать прочитать байты как текст.

    None — если ни одна кодировка не подошла или контент выглядит бинарным
    (много управляющих символов).
    """
    if not data:
        return ""
    text: str | None = None
    for enc in _TEXT_ENCODINGS:
        try:
            text = data.decode(enc)
            break
        except (UnicodeDecodeError, LookupError):
            continue
    if text is None:
        return None
    text = text.lstrip("\ufeff")  # BOM, если декодировали через plain utf-8

    head = text[:4096]
    ctrl = sum(
        1 for ch in head if ord(ch) < 32 and ch not in "\n\r\t\f\v"
    )
    if head and ctrl / len(head) > 0.02:
        return None  # похоже на бинарный мусор
    # NUL где-либо — точно не текст
    if "\x00" in text:
        return None
    return text


def create_router(
    config: Config,
    sessions: SessionManager,
    client: StrataClient,
    access: AccessManager,
    bot_username: str = "",
    bot_id: int = 0,
) -> Router:
    router = Router()
    # Активные генерации по chat_id — для отмены при новом сообщении
    active_generations: dict[int, asyncio.Task] = {}

    # Упоминание @botname (без учёта регистра, с границей слова)
    _mention_re = (
        re.compile(rf"@{re.escape(bot_username)}\b", re.IGNORECASE)
        if bot_username
        else None
    )

    def _is_private(message: Message) -> bool:
        return message.chat.type == "private"

    def _explicit_call(message: Message) -> bool:
        """Явный вызов бота: упоминание @botname или ответ на его сообщение."""
        if _mention_re is not None:
            text = message.text or message.caption or ""
            if _mention_re.search(text):
                return True
        reply = message.reply_to_message
        if (
            bot_id
            and reply is not None
            and reply.from_user is not None
            and reply.from_user.id == bot_id
        ):
            return True
        return False

    def _strip_mention(text: str) -> str:
        """Убрать упоминания @botname из текста запроса."""
        if _mention_re is None:
            return text
        return _mention_re.sub("", text).strip()

    # Доступ: сообщения от неразрешённых пользователей молча игнорируются.
    # Плюс: молча игнорируются устаревшие сообщения (например, накопившиеся,
    # пока бот был выключен, — Telegram доставляет их при старте).
    @router.message.outer_middleware()
    async def access_guard(handler, message, data):
        # aiogram отдаёт message.date как datetime (в сырых апдейтах — int)
        raw_date = message.date
        msg_ts = (
            raw_date.timestamp()
            if hasattr(raw_date, "timestamp")
            else float(raw_date or 0)
        )
        max_age = config.max_message_age_seconds
        age = time.time() - msg_ts
        if max_age > 0 and age > max_age:
            logger.info(
                "Ignored stale message from chat %s (age %.0f s > %d s)",
                message.chat.id, age, max_age,
            )
            return
        if message.from_user is None or not access.is_allowed(message.from_user.id):
            logger.debug(
                "Ignored message from unauthorized user %s",
                getattr(message.from_user, "id", "?"),
            )
            return
        # Авто-захват имени и тега из профиля Telegram (только для разрешённых)
        access.update_profile(message.from_user.id, _display_name(message.from_user))
        access.update_tag(message.from_user.id, message.from_user.username)
        return await handler(message, data)

    @router.message(CommandStart())
    async def cmd_start(message: Message) -> None:
        await message.answer(
            "Привет! Я бот-посредник к локальной языковой модели Strata.\n\n"
            "Просто напиши сообщение — я передам его модели и верну ответ.\n\n"
            "Команды:\n"
            "/help — справка\n"
            "/clear — сбросить историю диалога\n"
            "/status — состояние диалога и модели\n"
            "/id — ваш id\n\n"
            "Можно присылать файлы: текстовые документы читаю и передаю модели,\n"
            f"изображения распознаю. Лимит файла — {config.max_file_size_mb} МБ.\n"
            "Могу и сам отправить файл документом: попроси, например, "
            "«сделай CSV-таблицу…».\n\n"
            "В группах: добавь меня в чат и пиши "
            f"@{bot_username or 'имя бота'} вопрос — или ответь на моё сообщение.\n\n"
            f"История диалога хранится {config.session_ttl_minutes} мин "
            "без activity и сбрасывается командой /clear."
        )

    @router.message(Command("help"))
    async def cmd_help(message: Message) -> None:
        await message.answer(
            "Отправь сообщение — оно уйдёт в локальную модель Strata, "
            "ответ придёт сюда.\n\n"
            "Можно прикрепить файл:\n"
            "• текст (.txt, .md, .csv, код…) — сделаю то, что попросишь\n"
            "• PDF и DOCX — прочитаю содержимое\n"
            "• Excel (.xlsx, .xlsm) — прочитаю листы и ячейки\n"
            "• изображение — распознаю и опишу\n"
            "Файл можно прислать с подписью — это будет твой запрос.\n\n"
            "Могу отправить ответ файлом: попроси «сделай CSV/JSON/код…» — "
            "придёт готовый документ.\n\n"
            "В группах я отвечаю только на явный вызов: "
            f"@{bot_username or 'имя бота'} или ответом на моё сообщение.\n\n"
            "Команды:\n"
            "/clear — очистить историю диалога\n"
            "/status — модель, размер истории, активные диалоги\n"
            "/id — ваш id\n"
            "/add_user &lt;id&gt; — дать доступ (только админ)\n"
            "/rem_user &lt;id&gt; — забрать доступ (только админ)\n"
            "/users — список доступов (только админ)\n"
            "/name &lt;id&gt; &lt;имя&gt; — задать имя (только админ)\n"
            "/updateTags — обновить теги @username у всех (только админ)\n\n"
            "Модель знает ваши имена — я передаю ей, с кем вы говорите.\n\n"
            "Новое сообщение во время генерации отменяет предыдущий ответ."
        )

    @router.message(Command("clear"))
    async def cmd_clear(message: Message) -> None:
        existed = await sessions.reset(message.chat.id)
        await message.answer(
            "История диалога сброшена." if existed else "История диалога пуста."
        )

    @router.message(Command("status"))
    async def cmd_status(message: Message) -> None:
        api_ok = await client.ping()
        api_status = "✅ доступна" if api_ok else "❌ недоступна"
        await message.answer(
            f"Модель: <code>{config.strata_model}</code>\n"
            f"API: <code>{config.strata_api_url}</code> — {api_status}\n"
            f"Сообщений в истории этого чата: {sessions.history_size(message.chat.id)}\n"
            f"Активных диалогов: {sessions.active_count}"
        )

    # --- админ-команды ------------------------------------------------------

    @router.message(Command("id"))
    async def cmd_id(message: Message) -> None:
        assert message.from_user is not None
        role = "админ" if access.is_admin(message.from_user.id) else "пользователь"
        await message.answer(f"Ваш id: <code>{message.from_user.id}</code> ({role})")

    @router.message(Command("add_user"))
    async def cmd_add_user(message: Message, command: CommandObject) -> None:
        assert message.from_user is not None
        if not access.is_admin(message.from_user.id):
            return  # неадминам не отвечаем даже об отказе
        try:
            user_id = int((command.args or "").strip())
        except ValueError:
            await message.answer("Использование: /add_user &lt;id&gt;")
            return
        await message.answer(access.add_user(user_id))

    @router.message(Command("rem_user"))
    async def cmd_rem_user(message: Message, command: CommandObject) -> None:
        assert message.from_user is not None
        if not access.is_admin(message.from_user.id):
            return
        try:
            user_id = int((command.args or "").strip())
        except ValueError:
            await message.answer("Использование: /rem_user &lt;id&gt;")
            return
        await message.answer(access.remove_user(user_id))

    @router.message(Command("users"))
    async def cmd_users(message: Message) -> None:
        assert message.from_user is not None
        if not access.is_admin(message.from_user.id):
            return
        await message.answer(access.describe())

    @router.message(Command("updateTags", ignore_case=True))
    async def cmd_update_tags(message: Message) -> None:
        """/updateTags — обновить теги @username у всех пользователей из
        списков доступа (бот дёргает get_chat по каждому id).

        Сработает для тех, кто когда-либо писал боту; у остальных вернётся
        статус «недоступен».
        """
        assert message.from_user is not None
        if not access.is_admin(message.from_user.id):
            return
        ids = sorted(access.admins | access.users)
        if not ids:
            await message.answer("Списки доступа пусты — обновлять нечего.")
            return
        results: list[str] = []
        for uid in ids:
            try:
                chat = await message.bot.get_chat(uid)
            except TelegramAPIError:
                results.append(
                    f"{uid}: ❌ недоступен (пусть напишет боту /start)"
                )
                continue
            if chat.username:
                changed = access.update_tag(uid, chat.username)
                results.append(
                    f"{uid}: @{chat.username}"
                    + (" — обновлено" if changed else " — без изменений")
                )
            else:
                results.append(f"{uid}: ⚠️ у пользователя нет username")
        await message.answer(
            "Теги пользователей:\n" + "\n".join(results)
        )

    @router.message(Command("name"))
    async def cmd_name(message: Message, command: CommandObject) -> None:
        assert message.from_user is not None
        if not access.is_admin(message.from_user.id):
            return
        args = (command.args or "").strip()
        head, _, rest = args.partition(" ")
        try:
            user_id = int(head)
        except ValueError:
            await message.answer("Использование: /name &lt;id&gt; &lt;имя&gt;")
            return
        await message.answer(access.set_name(user_id, rest))

    # --- диалог с моделью ------------------------------------------------------

    @router.message(F.text)
    async def handle_text(message: Message) -> None:
        # В группах отвечаем только на явный вызов: @botname или ответ боту
        if not _is_private(message):
            if not _explicit_call(message):
                return
        text = _strip_mention(message.text or "")
        if not text.strip():
            await message.answer(
                f"Напишите вопрос после упоминания, например: "
                f"@{bot_username} привет!"
            )
            return
        await _run_dialog(message, text)

    @router.message(F.document | F.photo)
    async def handle_file(message: Message) -> None:
        if not _is_private(message) and not _explicit_call(message):
            return
        info = _file_info(message)
        if info is None:
            return
        file_id, size, mime, name, caption = info
        caption = _strip_mention(caption)
        logger.info(
            "File received: name=%r size=%s mime=%r",
            name, size, mime,
        )

        limit = config.max_file_size_mb * 1024 * 1024
        if size and size > limit:
            await message.answer(
                f"⚠️ Файл слишком большой: {size / 1024 / 1024:.1f} МБ. "
                f"Максимум — {config.max_file_size_mb} МБ "
                "(больше Telegram ботам не отдаёт)."
            )
            return

        data = await _download_with_retry(message.bot, file_id)
        if data is None:
            await message.answer(
                "😔 Не удалось скачать файл из Telegram. "
                "Если файл большой (> 20 МБ) — Telegram не отдаёт его ботам; "
                "попробуйте разбить файл на части или прислать поменьше."
            )
            return

        content, error, file_path = _build_file_content(data, mime, name, caption)
        if error is not None:
            await message.answer(error)
            return
        await _run_dialog(message, content, file_path=file_path)

    @router.message()
    async def handle_unsupported(message: Message) -> None:
        if not _is_private(message) and not _explicit_call(message):
            return
        await message.answer(
            "Этот тип сообщений я пока не понимаю. "
            "Пришлите текст или файл (документ / таблица / изображение)."
        )

    def _file_info(
        message: Message,
    ) -> tuple[str, int | None, str, str, str] | None:
        """(file_id, size, mime, name, caption) из документа или фото."""
        if message.photo:
            photo = message.photo[-1]  # максимальное разрешение
            return (
                photo.file_id,
                photo.file_size,
                "image/jpeg",
                f"photo_{photo.file_unique_id}.jpg",
                message.caption or "",
            )
        if message.document:
            doc = message.document
            return (
                doc.file_id,
                doc.file_size,
                doc.mime_type or "application/octet-stream",
                doc.file_name or "file",
                message.caption or "",
            )
        return None

    def _build_file_content(
        data: bytes, mime: str, name: str, caption: str
    ) -> tuple[Any, str | None, str | None]:
        """Файл -> (контент для модели, ошибка | None, путь к временному
        файлу с полным текстом | None).

        Путь заполняется, когда текст файла больше лимита: полный текст
        сохраняется на диск, а модели даётся протокол чтения по частям.
        """
        # Изображения — мультимодальный OpenAI-формат (модель их видит)
        if mime.startswith("image/"):
            b64 = base64.b64encode(data).decode("ascii")
            prompt = caption.strip() or "Опиши, что изображено на картинке."
            return (
                [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{b64}"},
                    },
                ],
                None,
                None,
            )

        # PDF и DOCX — извлекаем текст библиотеками
        lower = name.lower()
        if mime == "application/pdf" or lower.endswith(".pdf"):
            text = _extract_pdf_text(data)
            if text is None:
                return (
                    None,
                    f"⚠️ Не удалось прочитать PDF «{name}». "
                    "Возможно, файл повреждён или защищён паролем.",
                    None,
                )
        elif (
            "officedocument.wordprocessingml" in mime
            or "msword" in mime
            or lower.endswith(".docx")
        ):
            if lower.endswith(".doc"):
                return (
                    None,
                    f"⚠️ Формат «.doc» (старый Word) не поддерживается. "
                    "Пересохраните файл как .docx или PDF.",
                    None,
                )
            text = _extract_docx_text(data)
            if text is None:
                return (
                    None,
                    f"⚠️ Не удалось прочитать Word-документ «{name}».",
                    None,
                )
        elif (
            "spreadsheetml" in mime
            or "ms-excel" in mime
            or lower.endswith((".xlsx", ".xlsm", ".xls"))
        ):
            if lower.endswith(".xls"):
                return (
                    None,
                    f"⚠️ Формат «.xls» (старый Excel) не поддерживается. "
                    "Пересохраните файл как .xlsx или CSV.",
                    None,
                )
            text = _extract_xlsx_text(data)
            if text is None:
                return (
                    None,
                    f"⚠️ Не удалось прочитать Excel-файл «{name}». "
                    "Возможно, файл повреждён или защищён паролем.",
                    None,
                )
        else:
            # Остальное — пробуем прочитать как текст
            text = _decode_text(data)
            if text is None:
                return (
                    None,
                    f"⚠️ Файл «{name}» — бинарный формат или не текст. "
                    "Понимаю текстовые файлы, PDF, DOCX, XLSX и изображения.",
                    None,
                )

        if not (text or "").strip():
            return (
                None,
                f"⚠️ В файле «{name}» не найдено текстового содержимого "
                "(например, PDF — отсканированный, без текстового слоя).",
                None,
            )

        prompt = caption.strip() or "Прочитай файл и выполни запрос по его содержимому."
        max_chars = config.max_file_text_chars
        if len(text) > max_chars:
            # Большой файл: полный текст — на диск, модели — начало +
            # протокол чтения по частям (```read:start-end```).
            temp_path = _save_text_for_reads(text)
            note = _READ_PROTOCOL_NOTE.format(
                total_chars=len(text),
                total_lines=text.count("\n") + 1,
                shown=max_chars,
                path=temp_path,
                map=_build_line_map(text),
            )
            content = (
                f"{prompt}\n\n📄 Файл «{name}»:\n\n{note}\n\n"
                f"--- начало файла (первые {max_chars} символов из "
                f"{len(text)}):\n{text[:max_chars]}"
            )
            return content, None, temp_path

        content = f"{prompt}\n\n📄 Файл «{name}»:\n{text}"
        return content, None, None

    async def _run_dialog(
        message: Message, content: Any, file_path: str | None = None
    ) -> None:
        """Общий пайплайн: отмена прошлой генерации, lock, стриминг.

        file_path — временный файл с полным текстом большого вложения;
        удаляется после завершения диалогового хода.
        """
        chat_id = message.chat.id
        session = await sessions.get(chat_id)
        # Пересылки: модель должна знать, что текст пришёл не от собеседника
        content = _prepend_forward_note(content, _forward_note(message))

        # Отменяем предыдущую генерацию этого чата (если есть)
        old_task = active_generations.get(chat_id)
        if old_task is not None and not old_task.done():
            old_task.cancel()
            # Ждём, пока старый хендлер освободит lock
            for _ in range(100):
                if not session.lock.locked():
                    break
                await asyncio.sleep(0.05)
        if session.lock.locked():
            await message.answer("⏳ Предыдущий запрос ещё обрабатывается, подождите.")
            return

        async with session.lock:
            task = asyncio.current_task()
            assert task is not None
            active_generations[chat_id] = task
            try:
                await _stream_answer(
                    message, session, client, content, file_path=file_path
                )
            except asyncio.CancelledError:
                logger.info("Generation cancelled for chat %s", chat_id)
                return
            finally:
                if active_generations.get(chat_id) is task:
                    del active_generations[chat_id]
                if file_path:
                    try:
                        os.remove(file_path)
                    except OSError:
                        pass

    def _identity_system_message(message: Message) -> dict[str, str] | None:
        """Системное сообщение: реестр участников (id → имя, роль) и кто
        именно отправил текущее сообщение. None — если отправитель неизвестен.

        Реестр нужен, чтобы модель могла сопоставлять имена из файлов/документов
        с участниками чата (актуально для групп с общей памятью).
        """
        user = message.from_user
        if user is None:
            return None

        roster: list[str] = []
        for uid in sorted(access.admins | access.users):
            name = access.get_name(uid)
            tag = access.get_tag(uid)
            if name and tag:
                label = f"{name} (@{tag})"
            elif name:
                label = name
            elif tag:
                label = f"@{tag}"
            else:
                label = "имя неизвестно"
            role = "админ" if uid in access.admins else "пользователь"
            roster.append(f"{uid}: {label} ({role})")

        sender_name = access.get_name(user.id) or _display_name(user)
        sender_role = "админ" if access.is_admin(user.id) else "пользователь"
        sender_line = (
            f"{sender_name} (id {user.id}, {sender_role})"
            if sender_name
            else f"id {user.id}, {sender_role} (имя неизвестно)"
        )

        parts = []
        if roster:
            parts.append(
                "Участники с доступом к боту (Telegram id: имя, роль):\n"
                + "\n".join(roster)
                + "\nСопоставляй имена из документов и переписки с этим списком."
            )
        parts.append(
            f"Отправитель текущего сообщения: {sender_line}. "
            "Обращайся к нему по имени, когда уместно."
        )
        return {"role": "system", "content": "\n".join(parts)}

    async def _stream_answer(
        message: Message,
        session,
        client: StrataClient,
        content: Any,
        file_path: str | None = None,
    ) -> None:
        """Стриминг ответа модели.

        Если задан file_path (большой файл сохранён на диск) — агентский
        цикл чтения: блоки ```read:start-end``` в ответе модели
        перехватываются, соответствующие строки читаются с диска и
        досылаются следующим запросом (до MAX_FILE_READ_ITERATIONS раундов).
        """
        chat_id = message.chat.id
        placeholder = None
        try:
            try:
                placeholder = await message.answer("🤔 Генерирую ответ…")
            except Exception:
                logger.exception("Failed to send placeholder")

            await sessions.add_message(chat_id, "user", content)

            answer = ""
            read_iteration = 0
            while True:
                # Системная подсказка о собеседнике не сохраняется в историю —
                # она вычисляется заново для каждого запроса (актуально для групп).
                system_messages: list[dict[str, str]] = [
                    {"role": "system", "content": _FILE_PROTOCOL_NOTE}
                ]
                identity = _identity_system_message(message)
                if identity is not None:
                    system_messages.append(identity)
                # Бюджет истории = контекстное окно минус запас на ответ и
                # системные сообщения. Старые сообщения выбрасываются, чтобы
                # запрос гарантированно влез в окно (Strata не обрезает сама).
                fixed_tokens = sum(
                    estimate_message_tokens(m) for m in system_messages
                )
                budget = (
                    config.max_context_tokens
                    - _CONTEXT_RESERVE_TOKENS
                    - fixed_tokens
                )
                request_messages = [
                    *system_messages,
                    *trim_history_to_budget(session.history, budget),
                ]

                accumulated = ""
                last_edit = time.monotonic()
                try:
                    async for delta in client.chat_stream(request_messages):
                        accumulated += delta
                        now = time.monotonic()
                        if (
                            placeholder is not None
                            and accumulated.strip()
                            and now - last_edit >= config.stream_update_interval
                        ):
                            last_edit = now
                            try:
                                preview = _STREAM_FILE_OPEN_RE.sub(
                                    r"📎 \1\n", accumulated
                                )
                                preview = _STREAM_READ_OPEN_RE.sub(
                                    r"📖 read:\1\n", preview
                                )
                                await placeholder.edit_text(
                                    preview[:4096], parse_mode=None
                                )
                            except Exception:
                                pass  # не критично: пропустим обновление
                except asyncio.CancelledError:
                    # Генерацию прервали — убираем заглушку
                    if placeholder is not None:
                        try:
                            await placeholder.delete()
                        except Exception:
                            pass
                    raise

                answer = accumulated.strip()
                reads = extract_read_blocks(answer)
                if (
                    not reads
                    or file_path is None
                    or read_iteration >= MAX_FILE_READ_ITERATIONS
                ):
                    break

                # Модель запросила куски большого файла — читаем с диска
                # и подкармливаем следующим запросом.
                read_iteration += 1
                logger.info(
                    "File read round %s/%s (chat %s): %s block(s)",
                    read_iteration, MAX_FILE_READ_ITERATIONS, chat_id, len(reads),
                )
                await sessions.add_message(chat_id, "assistant", answer)
                parts = [
                    _read_file_lines(file_path, start, end)
                    for start, end in reads[:MAX_READ_BLOCKS_PER_TURN]
                ]
                if len(reads) > MAX_READ_BLOCKS_PER_TURN:
                    parts.append(
                        f"[проигнорировано блоков read: {len(reads)} "
                        f"> лимита {MAX_READ_BLOCKS_PER_TURN} за один ответ]"
                    )
                await sessions.add_message(
                    chat_id,
                    "user",
                    "Результат чтения файла (строки с номерами):\n"
                    + "\n\n".join(parts),
                )
                if placeholder is not None:
                    try:
                        await placeholder.edit_text(
                            f"📖 Читаю файл… "
                            f"(итерация {read_iteration}/{MAX_FILE_READ_ITERATIONS})",
                            parse_mode=None,
                        )
                    except Exception:
                        pass

            if (
                read_iteration >= MAX_FILE_READ_ITERATIONS
                and _READ_BLOCK_RE.search(answer)
            ):
                # Лимит итераций исчерпан — оставшиеся блоки read не
                # выполняем, заменяем пояснением для пользователя.
                answer = _READ_BLOCK_RE.sub(
                    "[чтение файла остановлено: достигнут лимит итераций]",
                    answer,
                )

            answer, _file_blocks = extract_file_blocks(answer)
            if not answer and not _file_blocks:
                raise StrataError("Модель вернула пустой ответ")
            # В историю — полный ответ (включая блоки файлов):
            # в следующем запросе модель видит, что именно она сгенерировала.
            await sessions.add_message(chat_id, "assistant", answer)
        except StrataUnavailable:
            logger.warning("Strata unavailable for chat %s", chat_id)
            await _safe_answer(message, placeholder, "🔌 Модель Strata сейчас недоступна.")
            return
        except StrataError as exc:
            # Заглушку не удаляем — в ней покажем текст ошибки
            await _safe_answer(message, placeholder, f"⚠️ {exc}")
            return
        except Exception:
            logger.exception("Unexpected error in _stream_answer")
            await _safe_answer(message, placeholder, "😔 Произошла внутренняя ошибка, смотрите логи.")
            return

        # Блоки ```file: → документы. Если отправить не удалось —
        # блок возвращается в текст и отрисуется как код.
        leftover = ""
        for name, content in _file_blocks:
            if await _send_file_document(message, name, content):
                continue
            logger.warning("Falling back to code block for %r", name)
            leftover += f"\n\n```file:{name}\n{content}\n```"
        answer_text = (answer + leftover).strip()

        # Стриминг завершён — убираем сообщение со стримом,
        # в чате остаётся только готовый ответ
        if placeholder is not None:
            try:
                await placeholder.delete()
            except Exception:
                pass
            placeholder = None

        if not answer_text:
            # Только файлы — документов достаточно, текстового ответа нет
            return

        # Финальный ответ.
        # 1) Rich Messages (markdown модели уходит как есть — таблицы и т.п.)
        # 2) fallback: Telegram HTML, потом plain text.
        chunks = split_text(answer_text, 4096)

        # 1) Пробуем Rich Messages для всех кусков (all-or-nothing на ответ;
        # при частичном успехе остаток уходит обычным путём).
        rich_done = 0
        if config.use_rich_messages:
            for i, chunk in enumerate(chunks):
                if not await _send_rich(message, chunk):
                    break
                rich_done = i + 1

        # 2) Остаток (или всё, если rich не сработал) — HTML с fallback.
        for i in range(rich_done, len(chunks)):
            chunk = chunks[i]
            html_chunk = to_telegram_html(chunk)
            if not await _send_with_fallback(message, chunk, html_chunk):
                try:
                    await message.answer("⚠️ Не удалось отправить полный ответ.")
                except Exception:
                    pass
                break

    async def _send_file_document(
        message: Message, name: str, content: str
    ) -> bool:
        """Отправить содержимое ```file: блока как документ. False — не вышло."""
        # Имя файла: без путей, без «..», осмысленная длина
        safe_name = os.path.basename(name.replace("\\", "/")).strip()
        safe_name = os.path.normpath(safe_name).replace("..", "_") or "file"
        if len(safe_name) > 128:
            stem, dot, ext = safe_name.rpartition(".")
            safe_name = (stem[:120] + dot + ext[:7]) if dot else safe_name[:128]
        try:
            await message.answer_document(
                BufferedInputFile(content.encode("utf-8"), filename=safe_name)
            )
            logger.info("Sent generated file %s (%d bytes)", safe_name, len(content))
            return True
        except TelegramAPIError as exc:
            logger.warning("Failed to send document %s: %s", safe_name, exc)
            return False
        except Exception:
            logger.exception("Unexpected error sending document %s", safe_name)
            return False

    async def _send_rich(message: Message, markdown: str) -> bool:
        """Отправить кусок ответа через Rich Messages. False — не вышло."""
        try:
            await message.bot(
                SendRichMessage(
                    chat_id=message.chat.id,
                    rich_message=InputRichMessage(markdown=markdown),
                )
            )
            return True
        except TelegramAPIError as exc:
            logger.info("Rich message failed, falling back: %s", exc)
            return False
        except Exception:
            logger.exception("Unexpected rich message error")
            return False

    async def _send_with_fallback(message: Message, plain: str, html_text: str) -> bool:
        """Отправить сообщение: сначала HTML, при ошибке парсинга — plain."""
        try:
            await message.answer(html_text, parse_mode="HTML")
            return True
        except TelegramBadRequest:
            try:
                await message.answer(plain, parse_mode=None)
                return True
            except Exception:
                logger.exception("Fallback send failed")
                return False
        except Exception:
            logger.exception("Send failed")
            return False

    async def _safe_answer(
        message: Message, placeholder, text: str
    ) -> None:
        """Заменить заглушку текстом ошибки (или отправить новым сообщением)."""
        if placeholder is not None:
            try:
                await placeholder.edit_text(text, parse_mode=None)
                return
            except Exception:
                pass
        try:
            await message.answer(text)
        except Exception:
            logger.exception("Failed to send error message")

    return router
