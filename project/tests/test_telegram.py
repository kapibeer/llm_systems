"""Feed updates through the actual aiogram router. No external Telegram or model API calls."""

import asyncio
import json
from io import BytesIO
from unittest.mock import AsyncMock

import httpx
import pytest
from aiogram import Bot, Dispatcher
from aiogram.types import Message, Update
from fakeredis.aioredis import FakeRedis
from PIL import Image

from app.bootstrap import create_app
from app.telegram import STALE, Assistant, read_photo
from domain.catalog import CATALOG, GAMES, game_scope
from domain.entities.dialog import Question, Reply
from domain.entities.search import Scope
from evaluation.dashboard import events, stats
from infrastructure.clients.models import ModelClient
from infrastructure.config.settings import Settings
from infrastructure.db.sessions import Sessions
from infrastructure.pages import LIMIT, page_image, prepare_photo
from infrastructure.telemetry import Log
from usecases.conversation import TTL, Session


def png():
    buf = BytesIO()
    Image.new("RGB", (20, 20)).save(buf, "PNG")
    return buf.getvalue()


def test_memory_ttl_isolation_eviction_reset(monkeypatch):
    async def scenario():
        import time

        clock = time.time()
        monkeypatch.setattr(time, "time", lambda: clock)
        async with FakeRedis() as db:
            store = Sessions(db, "test")
            scope = Scope(edition="inis")
            session = await store.choose(7, scope)
            other = await store.choose(8, scope)

            async def add(n, photo=None):
                old = session.photos
                session.remember(str(n), "Что это?", photo, Reply("clarify", "Какая карта?"), n)
                await store.save(7, session, old_photos=old, turn=str(n), photo=photo)

            await add(1, b"photo")
            blob = store.blob(7, session, "1")
            assert await store.photo(7, session) == b"photo"
            assert await store.photo(8, session) is None
            assert not other.history
            clock += TTL - 10
            await add(2)
            clock += 50
            assert (await store.load(7)).history == session.history
            assert await store.photo(7, session) == b"photo"
            assert await store.load(8) is None
            await add(3)
            assert len(session.messages) == 6 and session.photos == ["1"]
            await add(4, b"new")
            assert len(session.messages) == 6
            assert session.photos == ["4"] and not await db.exists(blob)
            assert session.budget <= 2000
            clock += TTL + 1
            assert await store.load(7) is None and await store.photo(7, session) is None
            session = await store.choose(7, scope)
            await add(5, b"newer")
            reset = await store.choose(7, scope)
            assert not reset.history and reset.id != session.id
            assert (await store.photo(7, session)) is None
            await store.clear(7)
            assert not await db.dbsize()

    asyncio.run(scenario())


def test_over_budget_turn_still_has_source_buttons():
    session = Session(scope=Scope(edition="ttr_europe"))
    reply = Reply("answer", "Ответ", citations=[{"file": "example.pdf", "page": 2}])
    session.remember("last", "я" * 2000, b"photo", reply, 1)
    assert session.budget <= 2000 and not session.photos
    assert session.response("last").pages == [("example.pdf", 2)]


def test_input_limits_and_invalid_image():
    assert Question("а" * 2000, None)
    img = png()
    assert prepare_photo(img + bytes(LIMIT - len(img))).startswith(b"\xff\xd8")
    for data in (b"", b"bad", b"\xff\xd8\xffnot-a-jpeg", img + bytes(LIMIT)):
        with pytest.raises(ValueError):
            prepare_photo(data)
    with pytest.raises(ValueError):
        page_image("../test.pdf", 1)
    for extra in (
        {"media_group_id": "many"},
        {"document": {"mime_type": "application/pdf"}},
        {"document": {"mime_type": "image/png", "file_size": LIMIT + 1}},
    ):
        from types import SimpleNamespace

        if "document" in extra:
            extra["document"] = SimpleNamespace(**extra["document"])
        with pytest.raises(ValueError):
            asyncio.run(read_photo(SimpleNamespace(**{"media_group_id": None, **extra}), None))


class ChatHarness:
    def __init__(self, assistant):
        self.dp = Dispatcher()
        self.dp.include_router(assistant.router())
        self.bot = Bot(token="123456:example")
        self.sent = []
        self.bot.session = AsyncMock(side_effect=self.send)
        self.bot.download = AsyncMock(side_effect=self.download)
        self.seq = 0

    @staticmethod
    async def download(image, destination, timeout):
        destination.write(png())

    @staticmethod
    def msg(chat_id, seq, **kwargs):
        return dict(
            message_id=seq,
            date=100000,
            chat={"id": chat_id, "type": "private"},
            **{"from": {"id": chat_id, "is_bot": False, "first_name": "Player"}},
            **kwargs,
        )

    async def send(self, bot, method, **kwargs):
        self.sent.append(method)
        if method.__api_method__ == "sendMessage":
            return Message.model_validate(
                self.msg(method.chat_id, 200 + self.seq, text=method.text), context={"bot": bot}
            )
        return True

    async def feed(self, chat=12345, *, callback=None, repeat=False, **kwargs):
        if not repeat:
            self.seq += 1
        raw = {"update_id": self.seq}
        msg = self.msg(chat, self.seq, **kwargs)
        if callback:
            raw["callback_query"] = {
                "data": callback,
                "id": str(self.seq),
                "from": msg["from"],
                "message": msg,
                "chat_instance": "fake",
            }
        else:
            raw["message"] = msg
        await self.dp.feed_update(self.bot, Update.model_validate(raw, context={"bot": self.bot}))


def test_game_menu_opens_chat_for_every_game(tmp_path):
    async def scenario():
        async with create_app() as app, FakeRedis() as db:
            store = Sessions(db, "test")
            client = ModelClient(Settings(openai_api_key="mock"))
            await client.close()
            app.client = client
            assistant = Assistant(app, store, Log(tmp_path))
            ask = AsyncMock(
                side_effect=[
                    Reply("clarify", "Обычная «Дюна: Империя» или «Восстание»?"),
                    Reply("answer", "Да, можете."),
                ]
            )
            assistant.agent.ask = ask
            harness = ChatHarness(assistant)
            send = harness.feed
            await send(text="/start")
            menu = harness.sent[-1].reply_markup.inline_keyboard
            assert [b.text for row in menu for b in row] == [
                "🏜️ Дюна: Империя",
                "☘️ Иниш",
                "🚂 Ticket to Ride",
                "🧭 Дорога приключений",
            ]
            for row, family in zip(menu, GAMES, strict=True):
                (button,) = row
                assert button.callback_data == "game:" + family
                await send(callback=button.callback_data)
                choice = harness.sent[-1]
                assert choice.text.startswith(button.text) and "Задайте вопрос" in choice.text
                assert choice.reply_markup is None
                session = await store.load(12345)
                assert session.scope == game_scope(family)
                db_rules = app.games[family]
                documents = {
                    db_rules.chunks[key].document_id for key in db_rules.allowed(session.scope)
                }
                assert set(CATALOG[family]["editions"]) <= documents
                assert set(CATALOG[family].get("expansions", {})) <= documents
            await send(callback="game:dune")
            assert (await store.load(12345)).scope == Scope(edition="dune")
            await send(text="Можно снова в Высший Совет?")
            await send(text="Восстание")
            first, second = [call.args[0] for call in ask.await_args_list]
            assert first.scope.edition == "dune" and first.edition == ""
            assert second.scope.edition == "uprising" and first.text in second.history
            assert (await store.load(12345)).scope.edition == "uprising"
            await send(callback="game:dune")
            await send(callback="addons:dune")
            assert harness.sent[-1].text == STALE
            session = await store.load(12345)
            assert session.scope == Scope(edition="dune")
            assert not session.history
            assert session.question("Играем в обычную Дюну", None, None).scope.edition == "imperium"
            await send(callback="game:adventure_road")
            session = await store.load(12345)
            assert session.question("Как начать?", None, None).edition == ""
            assert (
                session.question("У нас Истоки", None, None).scope.edition
                == "adventure_road_origins"
            )

    asyncio.run(scenario())


def test_status_edits_one_message_and_stops_before_answer(tmp_path, monkeypatch):
    from app import telegram

    monkeypatch.setattr(telegram, "STATUS_INTERVAL", 0.01)

    async def scenario():
        async with create_app() as app, FakeRedis() as db:
            store = Sessions(db, "test")
            app.client = ModelClient(Settings(openai_api_key="mock"))
            await app.client.close()
            assistant = Assistant(app, store, Log(tmp_path))
            harness = ChatHarness(assistant)
            await harness.feed(callback="game:inis")
            harness.sent.clear()

            async def answer(question, *, on_progress):
                for stage, status in [
                    ("search_rules", "📜 Роюсь в свитках…"),
                    ("search_symbols", "🧩 Ищу значки в справочнике…"),
                    ("compose", "📖 Сверяюсь с правилами…"),
                ]:
                    on_progress(stage)
                    async with asyncio.timeout(1):
                        while not any(item.text == status for item in harness.sent):
                            await asyncio.sleep(0.001)
                return Reply("clarify", "Какая карта?")

            assistant.agent.ask = answer
            await harness.feed(text="Что за значок?")
            first, *edits = harness.sent
            assert first.text == "🔎 Ищу правило…"
            assert {item.__api_method__ for item in edits} == {"editMessageText"}
            assert len({item.message_id for item in edits}) == 1
            assert edits[-1].text == "☘️ Иниш\n\nКакая карта?"
            await asyncio.sleep(0.03)
            assert harness.sent[-1] is edits[-1]
            assert "свитках" not in (await store.load(12345)).history

    asyncio.run(scenario())


def test_status_failure_does_not_interrupt_answer(monkeypatch):
    from types import SimpleNamespace

    from app import telegram

    monkeypatch.setattr(telegram, "STATUS_INTERVAL", 0)

    async def scenario():
        progress = SimpleNamespace(
            text="📷 Рассматриваю фото…", edit_text=AsyncMock(side_effect=OSError)
        )

        async def answer(question, *, on_progress):
            await asyncio.sleep(0.01)
            return Reply("clarify", "Какой значок?")

        question = Question("Что здесь?", Scope(edition="inis"), photo=png())
        reply = await telegram.ask_with_status(SimpleNamespace(ask=answer), question, progress)
        assert reply.action == "clarify"
        progress.edit_text.assert_awaited_once_with("🔍 Разглядываю детали…")

    asyncio.run(scenario())


def test_bot_roundtrip_and_private_telemetry(tmp_path):
    async def scenario():
        prompts = []

        async def handler(req):
            await asyncio.sleep(0)
            payload = json.loads(req.content)
            prompts.append(payload)
            last = payload["input"][-1]
            context = json.loads(payload["input"][1]["content"][-1]["text"])
            assert req.url == "https://api.openai.com/v1/responses"
            assert payload["reasoning"] == {"effort": "low"}
            assert "temperature" not in payload and not payload["store"]
            assert payload["model"] == "gpt-5.4" and "task" not in context
            assert {t["name"] for t in payload["tools"]} == {
                "search_rules",
                "search_symbols",
                "read_rules",
                "read_page",
            }
            if last.get("type") == "function_call_output":
                assert last["call_id"] == "call"
                assert payload["input"][-3]["encrypted_content"] == "private-state"
                doc = json.loads(last["output"])["documents"][0]
                key = doc["sections"][0]["rules"][0]["citation_id"]
                text = json.dumps(
                    {"action": "answer", "text": "Тестовый ответ", "citation_ids": [key]}
                )
                output = [{"type": "message", "content": [{"type": "output_text", "text": text}]}]
            else:
                assert "private-state" not in str(payload)
                output = [
                    {"type": "reasoning", "encrypted_content": "private-state"},
                    {
                        "type": "function_call",
                        "call_id": "call",
                        "name": "search_rules",
                        "arguments": '{"query":"карта"}',
                    },
                ]
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "output": output,
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                },
            )

        log = Log(tmp_path / "events")
        async with create_app() as app, FakeRedis() as db:
            store = Sessions(db, "test")
            client = ModelClient(Settings(openai_api_key="mock"))
            await client.close()
            async with httpx.AsyncClient(
                base_url="https://test.invalid/", transport=httpx.MockTransport(handler)
            ) as mock:
                client.http = mock
                app.client = client
                harness = ChatHarness(Assistant(app, store, log))
                send = harness.feed
                await send(text="/start")
                assert len(harness.sent[-1].reply_markup.inline_keyboard) == 4
                await send(callback="game:inis")
                assert (await store.load(12345)).scope.expansions is None
                await send(
                    caption="СекретноеФото",
                    photo=[
                        {
                            "file_id": "file",
                            "file_unique_id": "uid",
                            "width": 20,
                            "height": 20,
                            "file_size": len(png()),
                        }
                    ],
                )
                current = await store.load(12345)
                assert await store.photo(12345, current)
                result = harness.sent[-1]
                assert "Тестовый ответ" in result.text
                page, *_, like, solved = result.reply_markup.inline_keyboard
                await send(callback=page[0].callback_data)
                assert harness.sent[-1].photo.data.startswith(b"\xff\xd8")
                await send(callback=like[1].callback_data)
                await send(callback=like[0].callback_data)
                await send(callback=solved[1].callback_data)
                await send(text="А с ней?")
                assert len(prompts) == 4
                assert all("СекретноеФото" in str(p) and "image_url" in str(p) for p in prompts)
                size = len(harness.sent)
                await send(text="А с ней?", repeat=True)
                assert len(harness.sent) == size
                await send(text="/reset")
                assert not (await store.load(12345)).history
                assert not await store.photo(12345, current)
                await send(callback=page[0].callback_data)
                assert harness.sent[-1].text == STALE
                await send(text="/end")
                assert not await store.load(12345)

                chats = {1122334455: "ttr_europe", 77788: "adventure_road", 99112: "imperium"}
                for chat, edition in chats.items():
                    await store.choose(chat, Scope(edition=edition, expansions=()))
                await asyncio.gather(*(send(chat, text=f"ЧастнаяРеплика{chat}") for chat in chats))
                for chat, edition in chats.items():
                    session = await store.load(chat)
                    assert session.scope.edition == edition and str(chat) in session.history
                    assert not any(str(n) in session.history for n in chats if n != chat)
                assert not client.calls
                records = events(log.directory)
                live = [r for r in records if r["channel"] == "telegram"]
                assert all(r["action"] == "answer" for r in live)
                assert [r["input_tokens"] for r in live] == [20, 20, 20, 20, 20]
                assert len({r["trace_id"] for r in live}) == 5
                assert all(sum(s["name"] == "question" for s in r["spans"]) == 1 for r in live)
                for secret in (
                    "СекретноеФото",
                    "ЧастнаяРеплика",
                    "Тестовый ответ",
                    "base64",
                    "private-state",
                    "1122334455",
                ):
                    assert secret not in json.dumps(records, ensure_ascii=False)
                dashboard = stats(records)
                assert dashboard["like_pct"] == 100 and dashboard["solved_pct"] == 0
                assert dashboard["rub_total"] == 0
                assert dashboard["usd_total"] == 0.001

    asyncio.run(scenario())


def test_real_redis_private_socket(monkeypatch, tmp_path):
    """Optional real server; isolated socket with TCP and persistence disabled."""
    import os
    import shutil
    import subprocess

    from redis.asyncio import Redis

    from infrastructure.db import sessions

    binary = os.environ.get("TEST_REDIS_SERVER") or shutil.which("redis-server")
    if not binary:
        pytest.skip("Set TEST_REDIS_SERVER to run against a real Redis server")
    # Keep the Unix socket path below the macOS limit even in a long pytest directory.
    import tempfile
    from pathlib import Path

    monkeypatch.setattr(sessions, "TTL", 2)

    async def scenario(path):
        async with Redis(unix_socket_path=str(path)) as db:
            for _ in range(60):
                if proc.poll() is not None:
                    pytest.fail("Redis не запустился")
                if path.exists():
                    break
                await asyncio.sleep(0.05)
            assert path.exists()
            assert await asyncio.wait_for(db.ping(), timeout=3)
            store = Sessions(db, "test-secret")

            async def save(chat):
                session = await store.choose(chat, Scope(edition="inis"))
                data = f"photo-{chat}".encode()
                session.remember("id", "Вопрос", data, Reply("clarify", "Карта?"), 1)
                await store.save(chat, session, turn="id", photo=data)
                assert await store.photo(chat, session) == data
                return session

            a, b, c = await asyncio.gather(*(save(chat) for chat in [1, 2, 3]))
            await store.clear(1)
            assert not await store.load(1) and not await store.photo(1, a)
            await asyncio.sleep(1.15)
            await store.save(2, b)
            await asyncio.sleep(1.15)
            assert await store.load(2) == b and await store.photo(2, b) == b"photo-2"
            assert not await store.load(3) and not await store.photo(3, c)
            await store.clear(2)
            assert not await db.dbsize()

    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        path = Path(directory) / "redis.sock"
        with subprocess.Popen(
            [
                str(Path(binary).resolve()),
                "--port",
                "0",
                "--unixsocket",
                str(path),
                "--unixsocketperm",
                "700",
                "--save",
                "",
                "--appendonly",
                "no",
                "--dir",
                str(tmp_path),
            ],
            stdout=subprocess.DEVNULL,
        ) as proc:
            try:
                asyncio.run(scenario(path))
            finally:
                proc.terminate()


def test_photo_reply_uses_selected_message_and_access_list(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from app.telegram import allowed_users

    with pytest.raises(ValueError):
        allowed_users("not-a-number")
    assert allowed_users(" 1,2 ") == {1, 2}

    async def scenario():
        async with FakeRedis() as db:
            store = Sessions(db, "test")
            session = await store.choose(7, Scope(edition="inis"))
            for turn, n in [("first", 1), ("second", 3)]:
                session.remember(turn, "Вопрос", b"photo", Reply("answer", "Ответ"), n, n + 1)
                await store.save(7, session, turn=turn, photo=turn.encode())
            assert await store.photo(7, session, 1) == await store.photo(7, session, 2) == b"first"
            assert await store.photo(7, session) == b"second"
            assert await store.photo(7, session, 5) is None
            harness = ChatHarness(
                Assistant(SimpleNamespace(games={}, agent=Mock()), store, Log(tmp_path), users={7})
            )
            await harness.feed(42, text="/start")
            assert not harness.sent and not await store.load(42)

    asyncio.run(scenario())


def test_bot_startup_and_shutdown_without_network(tmp_path, monkeypatch):
    from app import telegram
    from infrastructure.config import settings

    async def scenario():
        import dotenv

        # No secrets from the working tree, no contact with a live chat.
        monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **kw: False)
        monkeypatch.setattr(settings, "ROOT", tmp_path)
        monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
        with pytest.raises(ValueError, match="TELEGRAM_BOT_TOKEN"):
            await telegram.run_bot(True)
        db = FakeRedis()
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456:example")
        monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "123")
        monkeypatch.setenv("OPENAI_API_KEY", "fake")
        monkeypatch.delenv("YC_PHOTO_BUCKET", raising=False)
        monkeypatch.setenv("REDIS_URL", "redis://test.invalid")
        monkeypatch.setattr(telegram, "configure_export", lambda: None)
        monkeypatch.setattr(telegram, "Log", lambda: Log(tmp_path))
        monkeypatch.setattr(telegram.Redis, "from_url", lambda *a, **kw: db)
        commands = AsyncMock()
        monkeypatch.setattr(Bot, "set_my_commands", commands)
        monkeypatch.setattr(Bot, "get_me", AsyncMock(return_value=True))

        async def polling(dispatcher, bot, **kw):
            assert set(kw["allowed_updates"]) == {"message", "callback_query"}
            assert kw["tasks_concurrency_limit"] >= 3
            await asyncio.sleep(0.05)

        monkeypatch.setattr(Dispatcher, "start_polling", polling)
        await telegram.run_bot(True)
        assert [c.command for c in commands.call_args.args[0]] == [
            "start",
            "game",
            "reset",
            "end",
            "help",
        ]
        assert events(tmp_path)[0]["ok"] is True

    asyncio.run(scenario())


def test_private_bucket_cleanup_and_retry(monkeypatch, caplog):
    import time

    from botocore.stub import Stubber

    from infrastructure.db.photos import PREFIX, Photos

    for var in ("YC_PHOTO_ACCESS_KEY_ID", "YC_PHOTO_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(var, "test-only")
    monkeypatch.setenv("YC_PHOTO_BUCKET", "test-private")
    monkeypatch.setenv("AWS_CONFIG_FILE", "/dev/null")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/dev/null")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    photos = Photos.configured()
    clock = time.time()
    monkeypatch.setattr(time, "time", lambda: clock)

    async def scenario():
        nonlocal clock
        async with FakeRedis() as db:
            store = Sessions(db, "secret", photos)
            session = await store.choose(7, Scope(edition="inis"))
            turn = "a" * 32
            key = photos.key(session.id, turn)
            params = {"Bucket": photos.bucket, "Key": key}
            upload = {
                **params,
                "Body": b"photo",
                "ContentType": "image/jpeg",
                "CacheControl": "no-store",
            }
            listing = {"Bucket": photos.bucket, "Prefix": PREFIX}
            listed = {"Contents": [{"Key": key}, {"Key": PREFIX + "unrelated.jpg"}]}
            session.remember(turn, "Вопрос", b"photo", Reply("answer", "Ответ"), 1)
            with Stubber(photos.client) as stub:
                stub.add_response("put_object", {}, upload)
                stub.add_response("get_object", {"Body": BytesIO(b"photo")}, params)
                stub.add_response("list_objects_v2", listed, listing)
                stub.add_client_error(
                    "delete_object",
                    service_error_code="InternalError",
                    service_message="private detail",
                    expected_params=params,
                )
                stub.add_response("list_objects_v2", listed, listing)
                stub.add_response("delete_object", {}, params)
                await store.save(7, session, turn=turn, photo=b"photo")
                assert await db.get(store.blob(7, session, turn)) == key.encode()
                assert await store.photo(7, session) == b"photo"
                assert await store.photo(8, session) is None
                await store.sweep()
                await store.clear(7)
                assert "private detail" not in caplog.text
                assert await store.photo(7, session) is None
                await store.sweep()
                stub.assert_no_pending_responses()
            with Stubber(photos.client) as stub:
                stub.add_response("put_object", {}, upload)
                stub.add_response("list_objects_v2", listed, listing)
                stub.add_response("delete_object", {}, params)
                await store.save(7, session, turn=turn, photo=b"photo")
                clock += TTL + 1
                assert await store.load(7) is None and not await store.photo(7, session)
                await store.sweep()
                stub.assert_no_pending_responses()
            with pytest.raises(ValueError):
                await photos.delete("unrelated-object")

    try:
        asyncio.run(scenario())
    finally:
        photos.client.close()
