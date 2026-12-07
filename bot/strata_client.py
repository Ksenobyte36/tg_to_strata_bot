"""Клиент к локальной Strata LLM (OpenAI-совместимый /v1/chat/completions)."""
from __future__ import annotations

import json
import logging
from typing import Any, AsyncIterator

import httpx

logger = logging.getLogger(__name__)


class StrataError(Exception):
    """Ошибка обращения к модели."""


class StrataUnavailable(StrataError):
    """Модель недоступна (нет соединения)."""


class StrataTimeoutError(StrataError):
    """Превышено время ожидания ответа модели."""


class StrataClient:
    def __init__(
        self,
        api_url: str,
        api_key: str,
        model: str,
        timeout: float = 300.0,
    ) -> None:
        self._api_url = api_url
        self._model = model
        self._timeout = timeout
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=10.0),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def ping(self, timeout: float = 5.0) -> bool:
        """Проверить доступность сервера. Любой HTTP-ответ = сервер жив."""
        try:
            url = httpx.URL(self._api_url).copy(path="/")
            await self._client.get(str(url), timeout=timeout)
            return True
        except httpx.HTTPError:
            return False

    async def chat(self, messages: list[dict[str, Any]]) -> str:
        """Отправить историю сообщений, вернуть текст ответа модели.

        messages: список {"role": "user"|"assistant", "content": str | list}.
        content — строка или list блоков OpenAI (text / image_url).
        """
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "stream": False,
        }
        try:
            response = await self._client.post(self._api_url, json=payload)
        except httpx.TimeoutException as exc:
            raise StrataTimeoutError(
                f"Модель не ответила за {self._timeout:.0f} секунд"
            ) from exc
        except httpx.HTTPError as exc:
            raise StrataUnavailable(f"Модель недоступна: {exc}") from exc

        if response.status_code != 200:
            body = response.text[:300]
            logger.error("Strata API error %s: %s", response.status_code, body)
            raise StrataError(
                f"Ошибка API ({response.status_code}): {body}"
            )

        data = response.json()
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            logger.error("Unexpected API response: %s", data)
            raise StrataError("Неожиданный формат ответа модели") from exc

        if not content or not content.strip():
            raise StrataError("Модель вернула пустой ответ")

        return content.strip()

    async def chat_stream(
        self, messages: list[dict[str, Any]]
    ) -> AsyncIterator[str]:
        """Стриминговый запрос к модели: SSE-чанки с дельтами текста.

        Бросает те же ошибки, что и chat().
        """
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "stream": True,
        }
        try:
            async with self._client.stream(
                "POST", self._api_url, json=payload
            ) as response:
                if response.status_code != 200:
                    body = (await response.aread()).decode(
                        errors="replace"
                    )[:300]
                    logger.error(
                        "Strata API error %s: %s", response.status_code, body
                    )
                    raise StrataError(
                        f"Ошибка API ({response.status_code}): {body}"
                    )

                async for line in response.aiter_lines():
                    line = line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[len("data:"):].strip()
                    if data == "[DONE]":
                        return
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        logger.warning("Skip malformed SSE line: %s", data[:200])
                        continue
                    try:
                        delta = chunk["choices"][0].get("delta", {}).get("content")
                    except (KeyError, IndexError, TypeError):
                        continue
                    if delta:
                        yield delta
        except httpx.TimeoutException as exc:
            raise StrataTimeoutError(
                f"Модель перестала отвечать ({self._timeout:.0f} сек тишины)"
            ) from exc
        except httpx.HTTPError as exc:
            raise StrataUnavailable(f"Модель недоступна: {exc}") from exc
