import asyncio
import base64
import json
import re
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Protocol

from domain.entities.dialog import Decision, PhotoReading, Question, Reply
from domain.entities.errors import ProviderError
from domain.entities.search import Document
from usecases.search import TOOL_SCHEMAS, TOOLS, SearchBackend, SearchUseCase

PROMPT = Path(__file__).with_name("agent_prompt.txt").read_text()
PHOTO_PROMPT = Path(__file__).with_name("photo_prompt.txt").read_text()
MAX_STEPS = 8
MAX_TOOLS = 12
TOOL_TIMEOUT = 6


class Chat(Protocol):
    async def chat(self, messages: list[dict], tools: list[dict]) -> dict: ...


def messages_for(question: Question, backend: SearchBackend) -> list[dict]:
    context = {
        "edition": question.scope.edition,
        "expansions": question.scope.expansions,
        "players": question.scope.players,
        "history": question.history,
        "question": question.text,
    }
    if question.photo:
        context["icon_guide"] = backend.icon_guide(question.scope)
    parts = []
    if question.photo:
        encoded = base64.b64encode(question.photo).decode()
        parts.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{question.image_type};base64,{encoded}"},
            }
        )
    parts.append({"type": "text", "text": json.dumps(context, ensure_ascii=False)})
    return [
        {"role": "system", "content": PHOTO_PROMPT if question.photo else PROMPT},
        {"role": "user", "content": parts},
    ]


class Agent:
    def __init__(self, model: Chat, backend: SearchBackend, documents: dict[str, Document]):
        self.model = model
        self.backend = backend
        self.documents = documents

    async def ask(self, question: Question) -> Reply:
        if question.unsupported_edition:
            return Reply(
                "refuse",
                f"В базе нет правил «{question.unsupported_edition}». Не могу подтвердить ответ.",
                reason="unsupported",
            )
        if not question.scope:
            return Reply(
                "clarify",
                "В какую версию вы играете — «Дюна: Империя» или «Восстание»?",
                reason="edition",
            )
        trace = []
        try:
            async with asyncio.timeout(30):
                reply = await self._loop(question, trace)
        except TimeoutError:
            reply = Reply(
                "error", "Не удалось ответить за 30 секунд. Попробуйте ещё раз.", reason="timeout"
            )
        except ProviderError as error:
            reply = Reply(
                "error",
                "Не удалось получить ответ от сервиса. Попробуйте позже.",
                reason=str(error),
            )
        reply.trace = trace
        return reply

    async def _loop(self, question: Question, trace: list[dict]) -> Reply:
        search = SearchUseCase(self.backend, question.scope)
        messages = messages_for(question, self.backend)
        began = perf_counter()
        repaired = False
        reading_photo = bool(question.photo)
        card_id = None
        photo_symbols = []
        for step in range(1, MAX_STEPS + 1):
            start = perf_counter()
            final = step == MAX_STEPS or start - began >= 16
            event = {
                "step": step,
                "type": "model",
                "phase": "photo" if reading_photo else "agent",
                "status": "interrupted",
            }
            trace.append(event)
            try:
                if final:
                    messages.append(
                        {
                            "role": "user",
                            "content": "Завершите поиск сейчас. Только итоговый JSON по имеющимся данным. Если данных мало, уточните вопрос или откажитесь.",
                        }
                    )
                message = await self.model.chat(
                    messages, [] if final or reading_photo else TOOL_SCHEMAS
                )
            except ProviderError as exc:
                event["status"] = str(exc)
                if exc.retryable and not repaired:
                    repaired = True
                    continue
                raise
            finally:
                event["ms"] = round((perf_counter() - start) * 1000)
            calls = message.get("tool_calls")
            try:
                if reading_photo:
                    reading = PhotoReading.model_validate_json(message.get("content"))
                    event["status"] = reading.action
                    if len(reading.targets) > 1 and not reading.selected:
                        event["status"] = "clarify"
                        if reading.kind == "board":
                            return Reply(
                                "clarify",
                                "На фото несколько ячеек. В какую именно вы хотите отправить агента?",
                            )
                        return Reply(
                            "clarify",
                            "На фото несколько объектов. Уточните, пожалуйста, какой именно вы имеете в виду?",
                        )
                    if reading.action == "clarify":
                        return Reply("clarify", reading.text)
                    if reading.kind == "card" and reading.object:
                        name = re.sub(r"[^а-яёa-z0-9]+", "_", reading.object.lower()).strip("_")
                        if name:
                            card_id = "dune:card:" + name
                    # Дальше агент получает только расшифровку и подтверждающие фрагменты.
                    messages = messages_for(replace(question, photo=None), self.backend)
                    evidence = await self._photo_evidence(reading, search, step, trace)
                    if isinstance(evidence, Reply):
                        return evidence
                    messages.append(
                        {
                            "role": "user",
                            "content": json.dumps(
                                {
                                    "photo_reading": reading.model_dump(),
                                    "symbol_lookup": evidence,
                                },
                                ensure_ascii=False,
                            ),
                        }
                    )
                    photo_symbols = reading.symbols
                    reading_photo = False
                    continue
                if not calls:
                    result = self._validate(
                        message.get("content"), search, bool(question.photo), photo_symbols
                    )
                    event["status"] = result.action
                    if card_id and result.action == "answer":
                        result.component_ids = [card_id]
                    return result
                if not isinstance(calls, list) or not all(
                    isinstance(c, dict)
                    and isinstance(c.get("id"), str)
                    and isinstance(c.get("function"), dict)
                    and c["function"].get("name") in TOOLS
                    and isinstance(c["function"].get("arguments"), str)
                    for c in calls
                ):
                    raise ValueError
            except (TypeError, ValueError):
                event["status"] = "invalid_format"
                if repaired:
                    return Reply(
                        "error",
                        "Не удалось проверить ответ. Попробуйте ещё раз.",
                        reason="invalid_format",
                    )
                repaired = True
                messages.append(
                    {
                        "role": "user",
                        "content": "Верните только JSON распознавания по схеме."
                        if reading_photo
                        else "Исправьте формат. Верните JSON по схеме, используйте только полученные citation_id. При нехватке данных выполните поиск или уточните вопрос.",
                    }
                )
                continue
            event["status"] = "tools"
            if final:
                break
            messages.append({"role": "assistant", "content": None, "tool_calls": calls})
            for call in calls:
                result = await self._tool(call["function"], search, step, trace)
                if isinstance(result, Reply):
                    return result
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
        return self._limit()

    async def _photo_evidence(self, reading, search, step, trace):
        if not reading.symbols:
            return {}
        names = list(dict.fromkeys(reading.symbols))[:5]
        function = {
            "name": "search_symbols",
            "arguments": json.dumps({"query": " | ".join(names)}, ensure_ascii=False),
        }
        result = await self._tool(function, search, step, trace)
        return result if isinstance(result, Reply) else json.loads(result)

    @staticmethod
    def _limit():
        return Reply(
            "refuse",
            "За отведённое число шагов не удалось подтвердить ответ по правилам.",
            reason="budget",
        )

    async def _tool(self, function: dict, search: SearchUseCase, step: int, trace: list[dict]):
        name = function["name"]
        for attempt in (1, 2):
            if sum(e["type"] == "tool" for e in trace) >= MAX_TOOLS:
                return self._limit()
            start = perf_counter()
            event = {"type": "tool", "step": step, "tool": name, "attempt": attempt}
            trace.append(event)
            try:
                async with asyncio.timeout(TOOL_TIMEOUT):
                    result = await search.run(name, function["arguments"])
                event.update(
                    status="ok",
                    rule_ids=[r.citation_id for r in result.rules],
                    symbol_ids=[s.id for s in result.symbols],
                )
                return result.model_dump_json(exclude_none=True)
            except ValueError:
                event["status"] = "invalid_arguments"
                return '{"error":"invalid_arguments","hint":"Проверьте аргументы и ID из предыдущих результатов."}'
            except (TimeoutError, ProviderError, OSError) as exc:
                event["status"] = str(exc) if isinstance(exc, ProviderError) else type(exc).__name__
                if isinstance(exc, ProviderError) and not exc.retryable:
                    raise
                if attempt == 2:
                    return Reply(
                        "error",
                        "Не удалось выполнить поиск по правилам. Попробуйте позже.",
                        reason="tool_failure",
                    )
            finally:
                event["ms"] = round((perf_counter() - start) * 1000)

    def _validate(
        self, content: str, search: SearchUseCase, has_photo: bool, photo_symbols: list[str]
    ) -> Reply:
        if not isinstance(content, str):
            raise TypeError
        decision = Decision.model_validate_json(
            content.strip().removeprefix("```json").removesuffix("```")
        )
        if re.search(r"(?:https?|file)://", decision.text, re.IGNORECASE):
            raise ValueError
        if bool(decision.citation_ids) != (decision.action == "answer"):
            raise ValueError
        if not set(decision.citation_ids).issubset(search.seen):
            raise ValueError
        citations = {}
        ids = list(decision.citation_ids)
        if decision.action == "answer":
            ids.extend(search.symbol_sources(photo_symbols))
        for key in dict.fromkeys(ids):
            item = search.seen[key]
            for trusted_id in (key, item.correction_id):
                if not trusted_id:
                    continue
                source = search.seen[trusted_id]
                doc = self.documents[source.document_id]
                if not 1 <= source.page <= doc.pages:
                    raise ValueError
                page = (doc.id, source.page)
                citations.setdefault(
                    page,
                    {
                        "document": doc.title,
                        "page": source.page,
                        "file": doc.file,
                        "citation_ids": [],
                    },
                )
                if trusted_id not in citations[page]["citation_ids"]:
                    citations[page]["citation_ids"].append(trusted_id)
        return Reply(
            decision.action,
            decision.text,
            list(citations.values()),
            list(dict.fromkeys(decision.component_ids)) if has_photo else [],
        )
