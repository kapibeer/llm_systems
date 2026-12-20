"""One session per chat. Redis keys and photo access expire together."""

import asyncio
import hmac
import logging
from hashlib import sha256

from redis.exceptions import RedisError

from infrastructure.db.photos import ERRORS, Photos
from usecases.conversation import TTL, Session

logger = logging.getLogger(__name__)


class Sessions:
    def __init__(self, client, secret, photos: Photos | None = None):
        self.db = client
        self.secret = secret.encode()
        self.photos = photos

    def key(self, chat):
        return "bg:" + hmac.new(self.secret, str(chat).encode(), sha256).hexdigest()

    def blob(self, chat, session, name):
        return f"{self.key(chat)}:{session.id}:{name}"

    async def load(self, chat):
        raw = await self.db.get(self.key(chat))
        return Session.model_validate_json(raw) if raw else None

    async def photo(self, chat, session, reply_to=None):
        if not session.photos:
            return None
        name = session.photos[-1]
        if reply_to is not None:
            name = next((m.turn for m in session.messages if m.message_id == reply_to), None)
            if name not in session.photos:
                return None
        blob = await self.db.get(self.blob(chat, session, name))
        if self.photos is None or blob is None:
            return blob
        key = self.photos.key(session.id, name)
        if blob != key.encode():
            return None
        return await self.photos.get(key)

    async def save(self, chat, session, *, old_photos=(), turn=None, photo=None):
        keys = set(session.photos)
        obsolete = set(old_photos) - keys
        if self.photos and photo and turn in keys:
            # Reserve the key before upload so a simultaneous cleanup cannot remove it.
            key = self.photos.key(session.id, turn)
            await self.db.set("photo:" + key, 1, ex=60)
            await self.photos.put(key, photo)
            photo = key.encode()
        async with self.db.pipeline(transaction=True) as trx:
            for name in obsolete:
                trx.delete(self.blob(chat, session, name))
                if self.photos:
                    trx.delete("photo:" + self.photos.key(session.id, name))
            for name in keys:
                key = self.blob(chat, session, name)
                if name == turn and photo:
                    trx.set(key, photo, ex=TTL)
                else:
                    trx.expire(key, TTL)
                if self.photos:
                    trx.set("photo:" + self.photos.key(session.id, name), 1, ex=TTL)
            trx.set(self.key(chat), session.model_dump_json(), ex=TTL)
            await trx.execute()
        await self._delete_files(session, obsolete)

    async def _delete_files(self, session, names):
        if self.photos and names:
            await asyncio.gather(
                *(self.photos.delete(self.photos.key(session.id, k)) for k in names)
            )

    async def clear(self, chat):
        session = await self.load(chat)
        if session:
            keys = [self.key(chat), *(self.blob(chat, session, k) for k in session.photos)]
            if self.photos:
                keys.extend("photo:" + self.photos.key(session.id, k) for k in session.photos)
            await self.db.delete(*keys)
            await self._delete_files(session, session.photos)

    async def choose(self, chat, scope):
        await self.clear(chat)
        session = Session(scope=scope)
        await self.save(chat, session)
        return session

    async def first(self, chat, update):
        # Дедупликация без хранения исходных идентификаторов Telegram.
        event = hmac.new(self.secret, f"{chat}:{update}".encode(), sha256).hexdigest()
        return await self.db.set(f"bg:event:{event}", 1, ex=TTL, nx=True)

    async def sweep(self):
        """Redis TTL revokes access immediately. Remove unreferenced objects on storage."""
        if self.photos:
            async for key in self.photos.keys():
                if not await self.db.exists("photo:" + key):
                    await self.photos.delete(key)

    async def cleanup_loop(self):
        while self.photos:
            try:
                await self.sweep()
            except (*ERRORS, RedisError):
                logger.warning("Очистка фото недоступна. Повтор через минуту.")
            await asyncio.sleep(60)
