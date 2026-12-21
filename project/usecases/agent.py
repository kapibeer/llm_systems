import asyncio
import base64
import json
import re
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Protocol

from domain.catalog import EDITIONS, GAMES, component_prefix, editions_for, family_for, scope_title
from domain.entities.dialog import EVIDENCE_GAPS, CatalogExamples, Decision, Question, Reply
from domain.entities.errors import ProviderError
from domain.entities.search import Document
from infrastructure.telemetry import capture, digest, recording, span
from usecases.search import (
    TOOL_SCHEMAS,
    TOOLS,
    SearchBackend,
    SearchUseCase,
    compact_output,
    grouped_output,
)

PROMPT = Path(__file__).with_name("agent_prompt.txt").read_text()
PHOTO_GUIDANCE = Path(__file__).with_name("photo_guidance.txt").read_text()
MAX_STEPS = 8
MAX_RULE_QUERIES = 3
MAX_CALLS_PER_STEP = 3
REQUEST_TIMEOUT = 60
FINAL_RESERVE = 15
ANSWER_LIMIT = 300
SHORT_LIMIT = 150
MAX_TOOLS = 12
TOOL_TIMEOUT = 6
Progress = Callable[[str], None]


_REFERENCE = r"[a-z][a-z0-9_]*\.\d{2}\.\d{2}"
_INLINE = re.compile(
    rf"(?<!\w)(?:citation_ids?\s*[:=]\s*)?{_REFERENCE}(?:\s*[,;]\s*{_REFERENCE})*(?!\w)",
    re.IGNORECASE,
)


def public_text(text: str) -> str:
    """Убираем служебные ссылки. Источники проверяются отдельно по citation_ids."""
    if not _INLINE.search(text):
        return text
    text = _INLINE.sub("", text)
    text = re.sub(r"\(\s*\)|\[\s*\]|\x60\s*\x60", "", text)
    text = re.sub(r"[ \t]+([.,!?;:])", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text).strip()
    if not any(ch.isalnum() for ch in text):
        raise ValueError("Нет текста ответа")
    return text


def decision_json(content: str) -> str:
    raw = content.strip().removeprefix("```json").removesuffix("```").strip()
    # Модель иногда дублирует пояснение перед единственным JSON на отдельной строке.
    prefix, sep, body = raw.partition("{")
    if sep and prefix.endswith("\n") and not any(c in prefix for c in "[]}"):
        return "{" + body
    return raw


def _unique_fields(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Повтор поля JSON")
    return data


def _parse(content: str):
    if not isinstance(content, str):
        raise TypeError
    return json.loads(decision_json(content), object_pairs_hook=_unique_fields)


def _check_length(action, text):
    if len(text) > (ANSWER_LIMIT if action == "answer" else SHORT_LIMIT):
        raise ValueError("Слишком длинная реплика")


_REFUSALS = {
    "strategy": "Я могу объяснить правила и допустимые действия. Решение о ходе остаётся за вами.",
    "no_evidence": "В правилах не нашлось подтверждения. Не могу дать однозначный ответ.",
    "out_of_scope": "Я отвечаю только на вопросы об официальных правилах выбранной игры.",
    "unrelated_image": "На фото не видно нужного игрового компонента. По этому снимку не могу объяснить его действие.",
}


def _decision(content):
    data = _parse(content)
    reason = data.get("reason") if isinstance(data, dict) else None
    gap = note = None
    if isinstance(data, dict) and data.get("action") == "refuse" and reason in _REFUSALS:
        data["text"] = _REFUSALS[data.pop("reason")]
        if reason == "no_evidence":
            # Не тратим дополнительный вызов на исправление служебных полей.
            value = data.pop("gap", None)
            if isinstance(value, str) and value in EVIDENCE_GAPS:
                gap = value
            detail = data.pop("missing_evidence", None)
            if isinstance(detail, str):
                note = " ".join(detail.split())[:160]
    return Decision.model_validate(data), reason, gap, note


class SearchBudget:
    """Не повторяем одинаковые вызовы и ограничиваем число поисковых запросов."""

    def __init__(self):
        self.used = set()
        self.remaining = MAX_RULE_QUERIES

    def select(self, calls):
        selected = []
        for call in calls:
            if len(selected) == MAX_CALLS_PER_STEP:
                break
            fn = call["function"]
            name = fn["name"]
            try:
                args = TOOLS[name][0].model_validate_json(fn["arguments"])
            except ValueError:
                # Инструмент вернёт модели стандартное сообщение об ошибке.
                selected.append(call)
                continue
            if name in ("search_rules", "search_symbols"):
                key = " ".join(args.query.casefold().split())
            elif name == "read_rules":
                key = tuple(sorted(set(args.ids)))
            else:
                key = (args.document_id, args.page)
            if (name, key) in self.used:
                continue
            if name == "search_rules":
                if not self.remaining:
                    continue
                self.remaining -= 1
            self.used.add((name, key))
            selected.append(call)
        return selected


class Chat(Protocol):
    async def chat(self, messages: list[dict], tools: list[dict]) -> dict: ...


def messages_for(
    question: Question, *, prompt: str = PROMPT, legacy_prefix=False, show_editions=True
) -> list[dict]:
    """Один контекст для всего диалога с моделью, включая результаты инструментов."""
    scope = question.scope
    context = {
        "game": GAMES[family_for(scope.edition)] if scope else question.game,
        "edition": scope.edition
        if scope and scope.edition in EDITIONS and not scope.only_addon
        else None,
        "expansions": scope.expansions if scope else None,
        "players": scope.players if scope else None,
        "history": question.history,
        "question": question.text,
    }
    if scope is None:
        context["supported_editions"] = [title for _, title in EDITIONS.values()]
    else:
        if show_editions and context["edition"] is None and not scope.only_addon:
            context["available_editions"] = {
                code: EDITIONS[code][1] for code in sorted(editions_for(scope.edition))
            }
        else:
            context["rules"] = scope_title(scope)
        if legacy_prefix and (question.photo or question.context_photo):
            context["component_prefix"] = component_prefix(scope)

    parts = []
    for label, data in (
        ("Фото из истории", question.context_photo),
        ("Фото вопроса", question.photo),
    ):
        if not data:
            continue
        parts.append({"type": "text", "text": label})
        encoded = base64.b64encode(data).decode()
        parts.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{question._mime(data)};base64,{encoded}"},
            }
        )
    parts.append({"type": "text", "text": json.dumps(context, ensure_ascii=False)})
    return [
        {"role": "system", "content": prompt},
        {"role": "user", "content": parts},
    ]


class Agent:
    prompt = PROMPT
    version = 16
    photo_guidance = PHOTO_GUIDANCE
    group_rules = True
    compact_search = False
    catalog_only = True
    show_editions = True
    reference_limit = 3
    timeout = REQUEST_TIMEOUT

    def __init__(
        self,
        model: Chat,
        backend: SearchBackend | None = None,
        documents: dict[str, Document] | None = None,
        *,
        games=None,
    ):
        self.games = games
        self.model = model
        self.backend = backend
        self.documents = documents or {}

    async def ask(self, question: Question, *, on_progress: Progress | None = None) -> Reply:
        if question.unsupported_edition:
            text = f"В базе нет правил «{question.unsupported_edition}». Не могу подтвердить ответ."
            return Reply(
                "refuse",
                text if len(text) <= SHORT_LIMIT else "В базе нет правил этой игры или редакции.",
                reason="unsupported",
            )
        trace = []
        try:
            async with asyncio.timeout(self.timeout):
                reply = await self._loop(question, trace, on_progress)
        except TimeoutError:
            reply = Reply(
                "error",
                f"Не удалось ответить за {self.timeout} секунд. Попробуйте ещё раз.",
                reason="timeout",
            )
        except ProviderError as error:
            reply = Reply(
                "error",
                "Слишком много данных для одного ответа. Сократите вопрос или пришлите один фрагмент фото."
                if str(error) == "context_limit"
                else "Не удалось получить ответ от сервиса. Попробуйте позже.",
                reason=str(error),
            )
        reply.trace = trace
        return reply

    def final_step(self, step, elapsed):
        return step >= MAX_STEPS - 1 or elapsed >= REQUEST_TIMEOUT - FINAL_RESERVE

    def search(self, scope):
        backend = self.games[family_for(scope.edition)] if self.games is not None else self.backend
        return SearchUseCase(backend, scope)

    def _references(self, search, events, shown):
        parts = []
        for event in events:
            for key in event.get("symbol_ids", ()):
                if key in shown or len(shown) >= self.reference_limit:
                    continue
                image = search.backend.symbol_images.get(key)
                if not image:
                    continue
                shown.add(key)
                parts.append({"type": "text", "text": key})
                parts.append({"type": "image_url", "image_url": {"url": image}})
        if not parts:
            return None
        hint = (
            "Образцы из справочника для сравнения с фото игрока. Совпадений может не быть. "
            "В component_ids включайте только объекты, о которых спросил игрок."
        )
        return {
            "role": "user",
            "content": CatalogExamples([{"type": "text", "text": hint}, *parts]),
        }

    async def _chat(self, messages, tools, event, final=False):
        start = perf_counter()
        step = event["step"]
        if final:
            messages.append(
                {
                    "role": "user",
                    "content": "Завершите поиск сейчас. Только итоговый JSON по имеющимся данным. Если данных мало, уточните вопрос или откажитесь.",
                }
            )
        try:
            event["final"] = final
            event["prompt"] = digest(messages[0]["content"])
            if recording():
                event["input_hash"] = digest(
                    json.dumps(messages, ensure_ascii=False, sort_keys=True)
                )
            with span(
                "model." + event["phase"],
                step=step,
                prompt=event["prompt"],
                final=final,
                messages=len(messages),
                input_hash=event.get("input_hash"),
            ) as model_span:
                message = await self.model.chat(messages, tools)
                capture(
                    event,
                    response={k: message[k] for k in ("content", "tool_calls") if k in message},
                )
                calls = message.get("tool_calls")
                model_span.set_attribute("tool_calls", len(calls) if isinstance(calls, list) else 0)
            return message
        except ProviderError as exc:
            event["status"] = str(exc)
            capture(event, retryable=exc.retryable)
            raise
        finally:
            event["ms"] = round((perf_counter() - start) * 1000)

    @staticmethod
    def _model_event(trace, step, phase):
        event = {"step": step, "type": "model", "phase": phase, "status": "interrupted"}
        trace.append(event)
        return event

    async def _loop(
        self, question: Question, trace: list[dict], on_progress: Progress | None
    ) -> Reply:
        began = perf_counter()
        prompt = self.prompt
        if self.photo_guidance and (question.photo or question.context_photo):
            prompt += "\n" + self.photo_guidance
        messages = messages_for(
            question,
            prompt=prompt,
            legacy_prefix=not self.catalog_only,
            show_editions=self.show_editions,
        )
        search = self.search(question.scope) if question.scope else None
        shown: set[str] = set()
        shown_rules: set[str] = set()
        budget = SearchBudget()
        repaired = False
        stalled = False
        for step in range(1, MAX_STEPS + 1):
            final = stalled or self.final_step(step, perf_counter() - began)
            tools = [] if final or search is None else TOOL_SCHEMAS
            if not budget.remaining:
                tools = [t for t in tools if t["function"]["name"] != "search_rules"]
            event = self._model_event(trace, step, "agent")
            if on_progress and search and search.seen:
                on_progress("compose")
            try:
                message = await self._chat(messages, tools, event, final)
            except ProviderError as exc:
                if not exc.retryable or repaired or step == MAX_STEPS:
                    raise
                repaired = True
                continue

            try:
                calls = self._calls(message)
                if not calls:
                    with span("validate", seen=len(search.seen) if search else 0) as check:
                        reply = self._validate(message.get("content"), search, question, trace)
                        check.set_attribute("action", reply.action)
                        check.set_attribute("pages", len(reply.citations))
                    event["status"] = reply.action
                    return reply
                if search is None:
                    raise ValueError
            except (TypeError, ValueError):
                event["status"] = "invalid_format"
                if repaired or step == MAX_STEPS:
                    return self._invalid()
                repaired = True
                content = message.get("content")
                if isinstance(content, str) and content.strip() and not message.get("tool_calls"):
                    messages.append({"role": "assistant", "content": content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Исправьте формат. Верните один JSON. Ответ до 300 символов с citation_ids "
                            "из найденных правил, уточнение или отказ до 150 без ссылок. "
                            "При сокращении сохраните вывод, условия и источники."
                        ),
                    }
                )
                continue

            if final:
                event["status"] = "search_stopped"
                return self._limit()
            calls = budget.select(calls)
            if not calls:
                event["status"] = "search_stopped"
                stalled = True
                continue
            event["status"] = "tools"
            messages.append({"role": "assistant", "content": None, "tool_calls": calls})
            if on_progress:
                for call in calls:
                    on_progress(call["function"]["name"])
            before = len(trace)
            outputs = await self._tools(calls, search, step, trace)
            for call, result in zip(calls, outputs):
                if isinstance(result, Reply):
                    return result
                # Process parallel results in message order, independent of completion order.
                if (
                    self.compact_search
                    and self.group_rules
                    and call["function"]["name"] in ("search_rules", "search_symbols")
                ):
                    result = compact_output(result, shown_rules)
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
            # Сначала закрываем все tool_calls, затем передаём картинки одним сообщением.
            if (question.photo or question.context_photo) and len(shown) < self.reference_limit:
                references = self._references(search, trace[before:], shown)
                if references:
                    messages.append(references)
                    event["reference_ids"] = sorted(shown)
        return self._limit()

    def _calls(self, message):
        calls = message.get("tool_calls")
        if calls is None:
            return []
        # Старые прогоны считали даже корректный большой пакет ошибкой формата.
        if not isinstance(calls, list) or (self.version < 13 and len(calls) > MAX_CALLS_PER_STEP):
            raise ValueError
        for call in calls:
            if not isinstance(call, dict) or not isinstance(call.get("id"), str):
                raise TypeError
            fn = call.get("function")
            if (
                not isinstance(fn, dict)
                or fn.get("name") not in TOOLS
                or not isinstance(fn.get("arguments"), str)
            ):
                raise ValueError
        return calls

    @staticmethod
    def _invalid():
        return Reply(
            "error", "Не удалось проверить ответ. Попробуйте ещё раз.", reason="invalid_format"
        )

    @staticmethod
    def _symbol_ids(ids, known):
        # Меняем только общий тип symbol при единственном совпадении в справочнике.
        result = []
        for key in ids:
            if ":symbol:" in key and key not in known:
                matches = [v for v in known if v.split(":")[-1] == key.split(":")[-1]]
                if len(matches) == 1:
                    key = matches[0]
            result.append(key)
        return list(dict.fromkeys(result))

    async def _sequential(self, calls, search, step, trace):
        outputs = []
        for call in calls:
            result = await self._tool(call["function"], search, step, trace)
            outputs.append(result)
            if isinstance(result, Reply):
                break
        return outputs

    async def _tools(self, calls, search, step, trace):
        functions = [call["function"] for call in calls]
        remaining = MAX_TOOLS - sum(e["type"] == "tool" for e in trace)
        # Только независимые запросы, с резервом на один повтор каждого.
        parallel = (
            1 < len(calls) <= MAX_CALLS_PER_STEP
            and 2 * len(calls) <= remaining
            and all(f["name"] in ("search_rules", "search_symbols") for f in functions)
            and len({(f["name"], f["arguments"]) for f in functions}) == len(calls)
        )
        if not parallel:
            return await self._sequential(calls, search, step, trace)
        logs = [[] for _ in calls]
        tasks = [
            asyncio.create_task(self._tool(f, search, step, log)) for f, log in zip(functions, logs)
        ]
        try:
            return await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            for log in logs:
                trace.extend(log)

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
            event = {
                "type": "tool",
                "step": step,
                "tool": name,
                "attempt": attempt,
                "status": "interrupted",
            }
            trace.append(event)
            try:
                capture(event, arguments=function["arguments"])
                with span("tool." + name, step=step, attempt=attempt) as tool_span:
                    async with asyncio.timeout(TOOL_TIMEOUT):
                        result = await search.run(name, function["arguments"])
                    tool_span.set_attribute("rules", [r.citation_id for r in result.rules])
                    tool_span.set_attribute("symbols", [r.id for r in result.symbols])
                    capture(event, output=result.model_dump(exclude_none=True))
                event.update(
                    status="ok",
                    rule_ids=[r.citation_id for r in result.rules],
                    symbol_ids=[s.id for s in result.symbols],
                )
                if self.group_rules:
                    return grouped_output(result)
                return result.model_dump_json(exclude_none=True)
            except ValueError:
                event["status"] = "invalid_arguments"
                return '{"error":"invalid_arguments","hint":"Проверьте аргументы и ID из предыдущих результатов."}'
            except (TimeoutError, ProviderError, OSError) as exc:
                event["status"] = str(exc) if isinstance(exc, ProviderError) else type(exc).__name__
                capture(event, retryable=getattr(exc, "retryable", True))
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

    def _validate(self, content, search, question, trace) -> Reply:
        decision, reason, gap, note = _decision(content)
        text = public_text(decision.text)
        _check_length(decision.action, text)
        pages = self._citations(decision, search)
        if reason == "no_evidence" and trace:
            event = trace[-1]
            event["gap"] = gap or "unspecified"
            if note:
                capture(event, missing_evidence=note)
        components = []
        if decision.action == "answer" and (question.photo or question.context_photo):
            known = {key for event in trace for key in event.get("symbol_ids", [])}
            components = self._symbol_ids(decision.component_ids, known)
            # Не превращаем ошибочный набор в верный, отбрасывая только лишние ID.
            if self.catalog_only and not known.issuperset(components):
                components = []
        return Reply(decision.action, text, pages, components, reason=reason)

    def _citations(self, decision, search, ids=None):
        if re.search(r"(?:https?|file)://", decision.text, re.IGNORECASE):
            raise ValueError
        if bool(decision.citation_ids) != (decision.action == "answer"):
            raise ValueError
        if ids is None:
            ids = decision.citation_ids
        if not ids:
            return []
        if search is None or not set(ids).issubset(search.seen):
            raise ValueError
        documents = self.documents or search.backend.documents
        citations = {}
        for key in dict.fromkeys(ids):
            item = search.seen[key]
            for trusted_id in (key, item.correction_id):
                if not trusted_id:
                    continue
                if trusted_id not in search.seen:
                    raise ValueError
                source = search.seen[trusted_id]
                doc = documents.get(source.document_id)
                if not doc or not 1 <= source.page <= doc.pages:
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
        return list(citations.values())
