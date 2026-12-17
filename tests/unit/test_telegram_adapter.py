from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from telegram.constants import ParseMode
from telegram.error import BadRequest

from app.interfaces.telegram_bot import TelegramBotConfig, TelegramCmpaBot
from app.services.cmpa_rag_service import CmpaAnswer, CmpaRagService


class _FakeService:
    def __init__(self, text: str = "*hello*") -> None:
        self._answer = CmpaAnswer(text=text, is_emergency=False, is_refusal=False)

    async def answer(self, query: str) -> CmpaAnswer:
        return self._answer


def _bot(service) -> TelegramCmpaBot:
    return TelegramCmpaBot(service=service, config=TelegramBotConfig(token="123456:test-token"))


def _update(text: str):
    message = SimpleNamespace(text=text, reply_text=AsyncMock())
    return SimpleNamespace(effective_message=message, message=message), message


def test_message_is_answered_with_markdown() -> None:
    update, message = _update("is lactose-free milk safe?")

    asyncio.run(_bot(_FakeService()).on_message(update, None))

    message.reply_text.assert_awaited_once_with("*hello*", parse_mode=ParseMode.MARKDOWN)


def test_falls_back_to_plain_text_when_telegram_rejects_markdown() -> None:
    update, message = _update("question")
    message.reply_text.side_effect = [BadRequest("Can't parse entities"), None]

    asyncio.run(_bot(_FakeService("*Guidance* for you")).on_message(update, None))

    assert message.reply_text.await_count == 2
    assert message.reply_text.await_args_list[1].args == ("Guidance for you",)
    assert "parse_mode" not in message.reply_text.await_args_list[1].kwargs


def test_start_command_greets_the_user() -> None:
    update, message = _update("/start")

    asyncio.run(_bot(_FakeService()).on_start(update, None))

    assert "CMPA" in message.reply_text.await_args.args[0]


def test_application_registers_start_and_text_handlers() -> None:
    application = _bot(_FakeService()).build_application()

    handler_types = {type(handler).__name__ for handler in application.handlers[0]}
    assert handler_types == {"CommandHandler", "MessageHandler"}


def test_user_text_with_markdown_characters_is_escaped_in_the_reply() -> None:
    service = CmpaRagService(
        index=_OneHitIndex(),
        metadata={"records": [{"id": "c1", "text": "Avoid milk proteins.", "metadata": {"section": "General"}}]},
        embedding_client=_UnitVectorClient(),
    )

    answer = asyncio.run(service.answer("is milk_free *safe* [really]?"))

    assert answer.is_refusal is False
    assert "milk\\_free \\*safe\\* \\[really]?" in answer.text


class _UnitVectorClient:
    class embeddings:  # noqa: N801 - mimics the OpenAI client attribute
        @staticmethod
        def create(model: str, input: list[str]):
            item = SimpleNamespace(embedding=[1.0, 0.0])
            return SimpleNamespace(data=[item for _ in input])


class _OneHitIndex:
    def search(self, query_vector, top_k: int):
        return [[1.0]], [[0]]
