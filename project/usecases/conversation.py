"""One private conversation per player, with references to its own photos."""

from dataclasses import dataclass
from secrets import token_hex

from pydantic import BaseModel, Field

from domain.catalog import EDITIONS, GAMES, family_for, resolve_edition, scope_title
from domain.entities.dialog import Question, Reply
from domain.entities.search import Scope

MAX_MESSAGES = 6
MAX_HISTORY_BYTES = 2000
TTL = 24 * 60 * 60


class Message(BaseModel):
    role: str
    text: str
    message_id: int | None = None
    photo: str | None = None
    turn: str
    pages: list[tuple[str, int]] = Field(default_factory=list)

    def line(self):
        return f"{self.role}: {self.text}" + (" [фото]" if self.photo else "")


class Session(BaseModel):
    id: str = Field(default_factory=lambda: token_hex(12))
    scope: Scope
    messages: list[Message] = Field(default_factory=list)
    last_message: int = 0
    # Если пара целиком не поместилась, кнопки последнего ответа всё равно работают.
    last_source: Message | None = None

    @property
    def history(self):
        return "\n".join(m.line() for m in self.messages)

    @property
    def budget(self):
        # Верхняя граница для byte-level BPE. Не нужен сетевой запрос к токенизатору.
        return len(self.history.encode("utf-8"))

    @property
    def photos(self):
        return [m.photo for m in self.messages if m.photo]

    def remember(self, turn, text, photo, reply, message_id, sent_id=None):
        self.last_message = message_id
        self.messages.extend(
            [
                Message(
                    role="Пользователь",
                    message_id=message_id,
                    text=text,
                    photo=turn if photo else None,
                    turn=turn,
                ),
                Message(
                    role="Ассистент",
                    text=reply.text,
                    message_id=sent_id,
                    turn=turn,
                    pages=[(c["file"], c["page"]) for c in reply.citations],
                ),
            ]
        )
        evicted = 0
        while len(self.messages) > MAX_MESSAGES or self.budget > MAX_HISTORY_BYTES:
            # Удаляем пару целиком, не оставляя ответ без вопроса.
            del self.messages[:2]
            evicted += 2
        self.last_source = None
        if not self.messages:
            self.last_source = Message(
                role="Ассистент",
                text="",
                turn=turn,
                pages=[(c["file"], c["page"]) for c in reply.citations],
            )
        return evicted

    def question(self, text, photo, previous):
        previous_reply = self.messages[-1].text.casefold() if self.messages else ""
        self.scope = resolve_edition(
            self.scope,
            text,
            after_clarification="?" in previous_reply,
        )
        return Question(
            text,
            self.scope,
            history=self.history,
            photo=photo,
            context_photo=previous,
            game=GAMES[family_for(self.scope.edition)],
            edition=scope_title(self.scope) if self.scope.edition in EDITIONS else "",
        )

    def response(self, turn):
        if self.last_source and self.last_source.turn == turn:
            return self.last_source
        return next((m for m in self.messages if m.turn == turn and m.role == "Ассистент"), None)


@dataclass
class Turn:
    session: Session
    reply: Reply
    trace_id: str
