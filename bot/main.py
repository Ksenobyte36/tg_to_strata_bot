"""Точка входа: запуск long polling бота."""
from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode

from .access import AccessManager
from .config import Config, load_config
from .handlers import create_router
from .sessions import SessionManager
from .strata_client import StrataClient

logger = logging.getLogger(__name__)

CLEANUP_INTERVAL_SECONDS = 300  # проверка истёкших сессий каждые 5 минут


async def cleanup_task(sessions: SessionManager) -> None:
    while True:
        await asyncio.sleep(CLEANUP_INTERVAL_SECONDS)
        removed = sessions.cleanup_expired()
        if removed:
            logger.info("Cleaned up %d expired sessions", removed)


async def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    config = load_config()

    bot = Bot(
        token=config.bot_token,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    sessions = SessionManager(
        ttl_seconds=config.session_ttl_minutes * 60,
        max_history_messages=config.max_history_messages,
    )
    client = StrataClient(
        api_url=config.strata_api_url,
        api_key=config.strata_api_key,
        model=config.strata_model,
        timeout=config.strata_timeout,
    )

    access = AccessManager(
        Path(os.getenv("USERS_FILE", "data/users.json"))
    )

    dp = Dispatcher()
    me = await bot.get_me()
    logger.info("Bot: @%s (id=%s)", me.username, me.id)
    dp.include_router(
        create_router(
            config,
            sessions,
            client,
            access,
            bot_username=me.username or "",
            bot_id=me.id,
        )
    )

    cleaner = asyncio.create_task(cleanup_task(sessions))
    try:
        logger.info("Starting bot, model=%s", config.strata_model)
        await bot.delete_webhook(drop_pending_updates=True)
        await dp.start_polling(bot)
    finally:
        cleaner.cancel()
        await client.close()
        await bot.session.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
