"""Конвертация markdown в Telegram HTML.

Поддерживаемое подмножество (то, что обычно выдаёт LLM):
- заголовки #..######  -> <b>
- **жирный**, __жирный__ -> <b>
- *курсив* -> <i>
- ~~зачёркнутый~~ -> <s>
- `код`, ```блоки кода``` -> <code>/<pre>
- [текст](ссылка) -> <a href>
- > цитаты -> <blockquote>
- списки - / * / 1.
- таблицы | a | b | -> выровненный <pre>
- --- горизонтальные линии

Конвертер намеренно консервативен: при сомнении оставляет текст как есть.
Отправка в Telegram всё равно защищена fallback'ом на plain text.
"""
from __future__ import annotations

import html
import re

_FENCED_CODE = re.compile(r"(```[\s\S]*?(?:```|$))")
_INLINE_CODE = re.compile(r"(`[^`\n]+`)")

_RE_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.*)$")
_RE_HR = re.compile(r"^\s{0,3}([-*_])(?:\s*\1){2,}\s*$")
_RE_UL = re.compile(r"^(\s*)[-*+]\s+(.*)$")
_RE_OL = re.compile(r"^(\s*)(\d+)[.)]\s+(.*)$")
_RE_QUOTE = re.compile(r"^\s{0,3}&gt;\s?(.*)$")

_RE_LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
_RE_STRIKE = re.compile(r"~~(.+?)~~")
_RE_BOLD_STAR = re.compile(r"\*\*(?!\s)(.+?)(?<!\s)\*\*")
_RE_BOLD_UNDER = re.compile(r"__(?!\s)(.+?)(?<!\s)__")
_RE_ITALIC = re.compile(r"(?<!\*)\*(?!\s)([^*\n]+?)(?<!\s)\*(?!\*)")

_RE_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
_RE_TABLE_DELIM = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def _apply_inline(text: str) -> str:
    """Инлайн-разметка. Текст уже экранирован."""
    text = _RE_LINK.sub(
        lambda m: f'<a href="{html.escape(m.group(2), quote=True)}">{m.group(1)}</a>',
        text,
    )
    text = _RE_STRIKE.sub(r"<s>\1</s>", text)
    text = _RE_BOLD_STAR.sub(r"<b>\1</b>", text)
    text = _RE_BOLD_UNDER.sub(r"<b>\1</b>", text)
    text = _RE_ITALIC.sub(r"<i>\1</i>", text)
    return text


def _format_code_block(token: str) -> str:
    lines = token.split("\n")
    # первая строка: ```[lang]
    body = "\n".join(lines[1:])
    if body.endswith("```"):
        body = body[:-3]
    return f"<pre>{html.escape(body.strip(chr(10)))}</pre>"


def _table_cell_clean(cell: str) -> str:
    """Очистка ячейки: убрать одну обрамляющую обёртку разметки.

    В <pre> инлайн-разметка не рендерится, поэтому `код`, **жирный**
    и т.п. вокруг всей ячейки раскрываются, а содержимое остаётся как есть.
    """
    cell = cell.strip()
    # `код` -> код (содержимое дословно, даже если внутри разметка)
    if len(cell) >= 2 and cell[0] == "`" and cell[-1] == "`":
        return cell[1:-1].strip()
    for marker in ("**", "__", "~~"):
        if (
            len(cell) > 2 * len(marker)
            and cell.startswith(marker)
            and cell.endswith(marker)
            and marker[0] not in cell[len(marker):-len(marker)]
        ):
            return cell[len(marker):-len(marker)].strip()
    if (
        len(cell) > 2
        and cell.startswith("*")
        and cell.endswith("*")
        and not cell.startswith("**")
    ):
        return cell[1:-1].strip()
    return cell


def _format_table(rows: list[str]) -> str:
    """Markdown-таблицу -> выровненный моноширинный блок <pre>."""
    parsed = [
        [_table_cell_clean(c) for c in row.strip().strip("|").split("|")]
        for row in rows
    ]
    ncols = max(len(r) for r in parsed)
    widths = [
        max((len(r[i]) for r in parsed if i < len(r)), default=0)
        for i in range(ncols)
    ]
    body_lines = []
    for r in parsed:
        cells = [
            (r[i] if i < len(r) else "").ljust(widths[i]) for i in range(ncols)
        ]
        body_lines.append("  ".join(cells).rstrip())
    return "<pre>" + html.escape("\n".join(body_lines)) + "</pre>"


def _format_plain_lines(segment: str) -> str:
    """Построчное форматирование текста без таблиц и кода."""
    out_lines: list[str] = []
    for line in segment.split("\n"):
        escaped = html.escape(line, quote=False)

        if _RE_HR.match(escaped):
            continue  # пропускаем горизонтальные линии

        m = _RE_HEADING.match(escaped)
        if m:
            out_lines.append(f"<b>{_apply_inline(m.group(2).strip())}</b>")
            continue

        m = _RE_QUOTE.match(escaped)
        if m:
            out_lines.append(f"<blockquote>{_apply_inline(m.group(1))}</blockquote>")
            continue

        m = _RE_UL.match(escaped)
        if m:
            out_lines.append(f"{m.group(1)}• {_apply_inline(m.group(2))}")
            continue

        m = _RE_OL.match(escaped)
        if m:
            out_lines.append(f"{m.group(1)}{m.group(2)}. {_apply_inline(m.group(3))}")
            continue

        out_lines.append(_apply_inline(escaped))

    return "\n".join(out_lines)


def _process_text_block(text: str) -> str:
    """Текстовый блок (без fenced-кода): сначала таблицы, потом остальное."""
    lines = text.split("\n")
    result: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            result.append(_format_inline_code("\n".join(buf)))
            buf.clear()

    i = 0
    while i < len(lines):
        # Таблица: строка с | + строка-разделитель |---|---|
        if (
            _RE_TABLE_ROW.match(lines[i])
            and i + 1 < len(lines)
            and _RE_TABLE_DELIM.match(lines[i + 1])
        ):
            flush()
            table_rows = [lines[i]]
            j = i + 2  # строку-разделитель пропускаем
            while j < len(lines) and _RE_TABLE_ROW.match(lines[j]):
                table_rows.append(lines[j])
                j += 1
            result.append(_format_table(table_rows))
            i = j
        else:
            buf.append(lines[i])
            i += 1
    flush()
    return "\n".join(result)


def _format_inline_code(text: str) -> str:
    """Inline-код + построчное форматирование обычного текста."""
    parts = _INLINE_CODE.split(text)
    out: list[str] = []
    for part in parts:
        if not part:
            continue
        if part.startswith("`") and part.endswith("`") and len(part) > 2:
            out.append(f"<code>{html.escape(part[1:-1])}</code>")
        else:
            out.append(_format_plain_lines(part))
    return "".join(out)


def to_telegram_html(text: str) -> str:
    """Сконвертировать markdown в Telegram HTML."""
    parts = _FENCED_CODE.split(text)
    result: list[str] = []
    for part in parts:
        if not part:
            continue
        if part.startswith("```"):
            result.append(_format_code_block(part))
        else:
            result.append(_process_text_block(part))
    return "".join(result)
