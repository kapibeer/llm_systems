"""Private Telegram UI. No message bodies or Telegram IDs in telemetry."""

import asyncio
import logging
import os
from contextlib import suppress
from io import BytesIO
from time import perf_counter
from weakref import WeakValueDictionary

from aiogram import Bot, Dispatcher, Router
from aiogram.enums import ChatType
from aiogram.exceptions import TelegramAPIError
from aiogram.types import (
    BotCommand,
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)
from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import RedisError

from app.bootstrap import create_app
from domain.catalog import CATALOG, GAMES, family_for, game_scope, scope_title
from infrastructure.db.photos import Photos
from infrastructure.db.sessions import Sessions
from infrastructure.pages import LIMIT, page_image, prepare_photo
from infrastructure.telemetry import (
    Log,
    configure_export,
    public_steps,
    request,
    result_fields,
    span,
)
from usecases.agent import REQUEST_TIMEOUT
from usecases.conversation import Turn

START = (
    "Я ИИ-помощник по правилам настольных игр. Могу ошибаться, поэтому показываю страницы правил.\n\n"
    "Выберите игру и задайте вопрос текстом или с фото. Чтобы вернуться к конкретному фото, ответьте на него в чате. Не присылайте личные данные. "
    "Вопрос, контекст и фото передаются из Telegram в OpenAI. {search_notice}"
    "История бота удаляется по /end или после суток бездействия.\n\n"
    "/game — сменить игру и очистить историю\n/reset — забыть диалог, оставить игру\n"
    "/end — завершить сессию"
)
STALE = "Эта кнопка устарела. Задайте вопрос ещё раз."
STATUS_INTERVAL = 2.0
STATUSES = {
    "photo": ("📷 Рассматриваю фото…", "🔍 Разглядываю детали…"),
    "search_rules": ("🔎 Ищу правило…", "📜 Роюсь в свитках…"),
    "search_symbols": ("🧩 Ищу значки в справочнике…", "🔍 Сверяю символы…"),
    "read_rules": ("📜 Роюсь в свитках…", "📚 Сверяю правила…"),
    "read_page": ("📖 Листаю книгу правил…", "🔍 Читаю мелкий шрифт…"),
    "compose": ("📖 Сверяюсь с правилами…", "✍️ Собираю ответ…"),
}
logger = logging.getLogger(__name__)


class InputError(ValueError):
    """Только эти сообщения об ошибке можно показать игроку."""


def allowed_users(raw):
    values = {s.strip() for s in raw.split(",") if s.strip()}
    if not all(key.isdecimal() and int(key) > 0 for key in values) or (raw.strip() and not values):
        raise ValueError("TELEGRAM_ALLOWED_USERS должен содержать числовые ID через запятую")
    return {int(key) for key in values}


def keyboard(rows):
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text=text, callback_data=code) for text, code in row]
            for row in rows
        ]
    )


def games():
    return keyboard(
        [[(f"{game['emoji']} {game['title']}", "game:" + key)] for key, game in CATALOG.items()]
    )


def game_heading(scope):
    return f"{CATALOG[family_for(scope.edition)]['emoji']} {scope_title(scope)}"


def controls(turn):
    rows = []
    for index, (file, page) in enumerate(turn.session.response(turn.trace_id).pages):
        caption = turn.reply.citations[index]["document"]
        rows.append([(f"📖 {caption} · стр. {page}", f"page:{turn.trace_id}:{index}")])
    rows.append([("👍 Полезно", f"like:{turn.trace_id}:1"), ("👎 Нет", f"like:{turn.trace_id}:0")])
    rows.append(
        [
            ("✅ Решено сразу", f"solved:{turn.trace_id}:1"),
            ("🔎 Нужен поиск", f"solved:{turn.trace_id}:0"),
        ]
    )
    return keyboard(rows)


async def ask_with_status(agent, question, progress):
    stage = "photo" if question.photo or question.context_photo else "search_rules"

    def update(name):
        nonlocal stage
        stage = name

    async def animate():
        last = progress.text
        while True:
            await asyncio.sleep(STATUS_INTERVAL)
            first, second = STATUSES[stage]
            text = second if last == first else first
            try:
                async with asyncio.timeout(1):
                    await progress.edit_text(text)
            except (TelegramAPIError, TimeoutError, OSError):
                return
            last = text

    # Обновления не задерживают поиск и прекращаются до отправки ответа.
    task = asyncio.create_task(animate())
    try:
        return await agent.ask(question, on_progress=update)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def read_photo(message, bot):
    if message.media_group_id:
        raise InputError("Пришлите одно фото отдельным сообщением.")
    if message.document:
        if message.document.mime_type not in {"image/jpeg", "image/png"}:
            raise InputError("Поддерживаю только JPEG и PNG до 10 МБ.")
        image = message.document
    elif message.photo:
        image = message.photo[-1]
    elif message.text:
        return None
    else:
        raise InputError("Пришлите текст или фотографию карты.")
    if not image.file_size or image.file_size > LIMIT:
        raise InputError("Фото должно быть до 10 МБ.")
    buf = BytesIO()
    await bot.download(image, destination=buf, timeout=10)
    try:
        return await asyncio.to_thread(prepare_photo, buf.getvalue())
    except ValueError as exc:
        raise InputError("Не удалось прочитать фото. Пришлите один JPEG или PNG до 10 МБ.") from exc


class Assistant:
    def __init__(self, app, store, log, *, capacity=3, users=None):
        self.users = users or set()
        self.app = app
        self.store = store
        self.log = log
        self.agent = app.agent()
        self.locks = WeakValueDictionary()
        self.capacity = asyncio.Semaphore(capacity)
        self.docs = {d.file: d for db in app.games.values() for d in db.documents.values()}

    def lock(self, chat):
        return self.locks.setdefault(chat, asyncio.Lock())

    async def on_message(self, message: Message, bot: Bot):
        if message.chat.type != ChatType.PRIVATE:
            return
        chat = message.chat.id
        if self.users and chat not in self.users:
            return
        started = perf_counter()
        async with self.lock(chat):
            if not await self.store.first(chat, "m" + str(message.message_id)):
                return
            cmd = (message.text or "").partition(" ")[0].partition("@")[0]
            if cmd in ("/start", "/help"):
                notice = ""
                if getattr(self.app, "indexes", {}):
                    provider = "Polza" if self.app.client.settings.polza_api_key else "OpenAI"
                    notice = f"Поисковые запросы для векторного поиска обрабатывает {provider}. "
                await message.answer(START.format(search_notice=notice), reply_markup=games())
                return
            if cmd in ("/end", "/game"):
                await self.store.clear(chat)
                if cmd == "/game":
                    await message.answer("Выберите игру.", reply_markup=games())
                else:
                    await message.answer(
                        "Сессия завершена. История очищена, фото больше недоступны боту. Для новой партии — /start."
                    )
                return
            if cmd == "/reset":
                session = await self.store.load(chat)
                if session:
                    await self.store.choose(chat, session.scope)
                    await message.answer("История очищена. Игра — " + scope_title(session.scope))
                else:
                    await message.answer("Выберите игру.", reply_markup=games())
                return
            if cmd.startswith("/"):
                await message.answer("Доступные команды — /start, /game, /reset, /end и /help.")
                return
            await self._handle(message, bot, started)

    async def _handle(self, message, bot, started):
        record = {}
        try:
            with request(
                "telegram",
                photo=bool(message.photo or message.document),
                queued_ms=round((perf_counter() - started) * 1000, 3),
            ) as record:
                record["cost_rub"] = 0
                record["cost_usd"] = 0
                session = await self._read_session(message, record)
                if session is None:
                    return
                with self.app.client.request_calls() as calls:
                    try:
                        await self._answer(message, bot, session, started, record, calls)
                    finally:
                        if "steps" not in record and calls:
                            record["cost_rub"] = None
                            record["cost_usd"] = None
                            record["steps"] = sum(
                                c.kind in ("chat/completions", "responses") for c in calls
                            )
        finally:
            if record:
                self.log.write(record)

    async def _read_session(self, message, record):
        with span("session.read") as state:
            session = await self.store.load(message.chat.id)
            if session is None:
                record["action"] = "clarify"
                await message.answer(
                    "Сначала выберите игру, затем пришлите вопрос.", reply_markup=games()
                )
                return None
            if message.message_id <= session.last_message:
                record["action"] = "duplicate"
                return None
            record.update(
                history_size=session.budget,
                history_hit=bool(session.messages),
                history_count=len(session.messages),
            )
            state.set_attribute("messages", len(session.messages))
            state.set_attribute("photo_count", len(session.photos))
            return session

    async def _answer(self, message, bot, session, started, record, calls):
        progress = None
        text = message.text or message.caption or ""
        try:
            if not text.strip() and message.text:
                raise InputError("Пришлите вопрос текстом или с фотографией.")
            if len(text) > 2000:
                raise InputError("Сократите вопрос до 2 000 символов.")
            remaining = REQUEST_TIMEOUT - 1 - (perf_counter() - started)
            if remaining <= 0:
                raise TimeoutError
            async with asyncio.timeout(remaining), self.capacity:
                with span("input") as reading:
                    photo = await read_photo(message, bot)
                    reply_to = message.reply_to_message
                    previous = await self.store.photo(
                        message.chat.id, session, reply_to.message_id if reply_to else None
                    )
                    question = session.question(text, photo, previous)
                    record["edition"] = question.scope.edition
                    record["photo"] = bool(photo or previous)
                    reading.set_attribute("context_photo", previous is not None)
                stage = "photo" if record["photo"] else "search_rules"
                progress = await message.answer(STATUSES[stage][0])
                reply = await ask_with_status(self.agent, question, progress)
                record.update(result_fields(reply, calls))
                record["model"] = self.app.client.settings.chat_model
                record["steps_detail"] = public_steps(reply.trace)
                turn = Turn(session, reply, record["trace_id"])
                if reply.action != "error":
                    await self._remember(turn, message, progress, text, photo, record)
            markup = controls(turn) if session.response(turn.trace_id) else None
            with span("telegram.deliver"):
                output = game_heading(session.scope) + "\n\n" + reply.text
                async with asyncio.timeout(max(0.1, REQUEST_TIMEOUT - (perf_counter() - started))):
                    await progress.edit_text(
                        output, reply_markup=markup, disable_web_page_preview=True
                    )
        except (InputError, TimeoutError) as exc:
            record["action"] = "error"
            record["reason"] = "timeout" if isinstance(exc, TimeoutError) else "input"
            error = (
                f"Не удалось ответить за {REQUEST_TIMEOUT} секунд. Попробуйте ещё раз."
                if isinstance(exc, TimeoutError)
                else str(exc)
            )
            if progress:
                await progress.edit_text(error)
            else:
                await message.answer(error)

    async def _remember(self, turn, message, progress, text, photo, record):
        with span("session.write") as saved:
            session = turn.session
            old = session.photos
            evicted = session.remember(
                turn.trace_id, text, photo, turn.reply, message.message_id, progress.message_id
            )
            record.update(evicted=evicted, history_after=session.budget)
            saved.set_attribute("evicted", evicted)
            saved.set_attribute("messages", len(session.messages))
            await self.store.save(
                message.chat.id, session, old_photos=old, turn=turn.trace_id, photo=photo
            )

    async def on_callback(self, callback: CallbackQuery):
        if (
            not isinstance(callback.message, Message)
            or callback.message.chat.type != ChatType.PRIVATE
        ):
            await callback.answer()
            return
        message = callback.message
        chat = message.chat.id
        if chat != callback.from_user.id or (self.users and chat not in self.users):
            await callback.answer(STALE)
            return
        async with self.lock(chat):
            if not await self.store.first(chat, "c" + callback.id):
                await callback.answer()
                return
            parts = (callback.data or "").split(":")
            match parts:
                case ["games"]:
                    await callback.answer()
                    await message.edit_text("Выберите игру.", reply_markup=games())
                    return
                case ["game", family] if family in GAMES:
                    scope = game_scope(family)
                case [action, turn, value] if action in ("page", "like", "solved"):
                    session = await self.store.load(chat)
                    answer = session.response(turn) if session else None
                    if not answer or not value.isdecimal():
                        await callback.answer(STALE)
                        return
                    if action == "page" and int(value) < len(answer.pages):
                        file, page = answer.pages[int(value)]
                        doc = self.docs.get(file)
                        if doc and 1 <= page <= doc.pages:
                            await callback.answer("Открываю страницу…")
                            try:
                                image = await asyncio.to_thread(page_image, file, page)
                                await message.answer_photo(
                                    BufferedInputFile(image, filename="page.jpg"),
                                    caption=f"{doc.title} · стр. {page}",
                                )
                            except (OSError, ValueError, RuntimeError, TelegramAPIError):
                                await message.answer(
                                    f"Не удалось показать страницу. Источник — {doc.title}, стр. {page}."
                                )
                        else:
                            await callback.answer(STALE)
                            return
                    elif action != "page" and value in ("0", "1"):
                        self.log.write(
                            {
                                "channel": "feedback",
                                "trace_id": turn,
                                "metric": action,
                                "model": self.app.client.settings.chat_model,
                                "value": int(value),
                            }
                        )
                        await callback.answer("Спасибо за оценку!")
                    else:
                        await callback.answer(STALE)
                        return
                    await self.store.save(chat, session)
                    return
                case _:
                    await callback.answer(STALE)
                    return
            await self.store.choose(chat, scope)
            await callback.answer()
            await message.edit_text(
                game_heading(scope)
                + "\n\nЗадайте вопрос или пришлите фото с подписью.\nСменить игру — /game",
            )

    def router(self):
        router = Router()
        router.message.register(self.on_message)
        router.callback_query.register(self.on_callback)

        @router.error()
        async def error(event):
            # Не передаём объект события, исключение и параметры запроса в логи.
            logger.error("Ошибка обработки Telegram: %s", type(event.exception).__name__)
            msg = event.update.message
            if msg and msg.chat.type == ChatType.PRIVATE:
                with suppress(TelegramAPIError):
                    await msg.answer("Сервис временно недоступен. Попробуйте позже.")
            return True

        return router


async def monitor(db, bot, log):
    while True:
        start = perf_counter()
        try:
            async with asyncio.timeout(5):
                ok = await db.ping() and await bot.get_me(request_timeout=3)
        except (RedisError, TelegramAPIError, TimeoutError, OSError):
            ok = False
        log.write({"channel": "health", "ok": bool(ok)})
        log.cleanup()
        await asyncio.sleep(max(0, 60 - (perf_counter() - start)))


async def run_bot(lexical=False):
    from dotenv import load_dotenv

    from infrastructure.config.settings import ROOT

    load_dotenv(ROOT / ".env", interpolate=False)
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise ValueError("Задайте TELEGRAM_BOT_TOKEN в project/.env")
    users = allowed_users(os.getenv("TELEGRAM_ALLOWED_USERS", ""))
    configure_export()
    logging.getLogger("aiogram").setLevel(logging.CRITICAL)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    db = Redis.from_url(
        os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0"),
        socket_timeout=3,
        socket_connect_timeout=3,
        retry=Retry(NoBackoff(), 0),
    )
    log = Log()
    try:
        try:
            await db.ping()
        except RedisError:
            raise ValueError("Redis недоступен. Проверьте REDIS_URL.") from None
        async with create_app(online=True, hybrid=not lexical) as app, Bot(token) as bot:
            store = Sessions(db, token, Photos.configured())
            assistant = Assistant(app, store, log, users=users)
            dp = Dispatcher()
            dp.include_router(assistant.router())
            await bot.set_my_commands(
                [
                    BotCommand(command=cmd, description=description)
                    for cmd, description in [
                        ("start", "Начать"),
                        ("game", "Сменить игру"),
                        ("reset", "Очистить историю"),
                        ("end", "Завершить сессию"),
                        ("help", "Помощь"),
                    ]
                ]
            )
            task = asyncio.create_task(monitor(db, bot, log))
            cleaner = asyncio.create_task(store.cleanup_loop())
            try:
                await dp.start_polling(
                    bot, allowed_updates=dp.resolve_used_update_types(), tasks_concurrency_limit=12
                )
            finally:
                task.cancel()
                cleaner.cancel()
                await asyncio.gather(task, cleaner, return_exceptions=True)
                if store.photos:
                    store.photos.client.close()
    finally:
        await db.aclose()
