"""Check that TELEGRAM_BOT_TOKEN works by asking Telegram who the bot is (getMe).

    python scripts/check_telegram.py

Reads the token from the environment or from .env. The token is never printed.
"""
from __future__ import annotations

import asyncio
import os
import sys

from dotenv import load_dotenv
from telegram import Bot
from telegram.error import InvalidToken, NetworkError, TelegramError


async def main() -> None:
    load_dotenv()
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token or token == "your_bot_token_here":
        sys.exit("Set TELEGRAM_BOT_TOKEN (see .env.example) before running this check.")

    try:
        async with Bot(token) as bot:
            me = await bot.get_me()
    except InvalidToken:
        sys.exit("Telegram rejected the token (wrong, or revoked in @BotFather).")
    except NetworkError as error:
        sys.exit(f"Could not reach Telegram: {error}")
    except TelegramError as error:
        sys.exit(f"Telegram returned an error: {error}")

    print(f"OK: token accepted, connected as @{me.username}")


if __name__ == "__main__":
    asyncio.run(main())
