"""One fixed retrieval round, followed by a single multimodal generation."""

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from subprocess import SubprocessError
from time import perf_counter

from domain.entities.dialog import Reply
from usecases.agent import Agent, messages_for
from usecases.search import SearchUseCase

# Сохраняем условия контрольного прогона при изменении промпта агента.
PROMPT_V13 = Path(__file__).with_name("agent_prompt_v13.txt").read_text()
RAG_PROMPT = PROMPT_V13.replace(
    "Сами выбирайте инструменты. Найдите правило по названию, описанию или эффекту. "
    "Если не хватает условия, прочитайте соседний фрагмент или уточните поиск.",
    "Поиск уже выполнен. Используйте только приложенные результаты поиска и материалы игрока.",
).replace("вызовите search_symbols и возьмите", "возьмите")


class HybridRag(Agent):
    label = "rag"
    version = 13
    photo_guidance = ""
    reference_limit = 5
    prompt = RAG_PROMPT

    async def _loop(self, question, trace, on_progress):
        return await self._generate(question, trace)

    async def _generate(self, question, trace, ocr_text=""):
        messages = messages_for(question, prompt=self.prompt)
        if ocr_text:
            messages[1]["content"].append({"type": "text", "text": "OCR\n" + ocr_text})
        search = self.search(question.scope) if question.scope else None
        if search:
            # Give precedence to the current question, then the most recent dialogue.
            text = question.text.strip()[:350]
            if ocr_text:
                text = f"{text} {ocr_text}".strip()[:350]
            remaining = 350 - len(text) - 1
            history = question.history[-remaining:] if remaining > 0 else ""
            query = f"{text} {history}".strip()
            query = query or "Компонент на фотографии"
            names = ["search_rules"]
            if question.photo or question.context_photo:
                names.append("search_symbols")
            calls = [
                {
                    "function": {
                        "name": name,
                        "arguments": json.dumps({"query": query}, ensure_ascii=False),
                    }
                }
                for name in names
            ]
            outputs = await self._tools(calls, search, 1, trace)
            for name, result in zip(names, outputs):
                if isinstance(result, Reply):
                    return result
                messages.append({"role": "user", "content": name + "\n" + result})
            if len(names) == 2:
                references = self._references(search, trace, set())
                if references:
                    messages.append(references)
        event = self._model_event(trace, 1, self.label)
        answer = await self._chat(messages, [], event)
        try:
            reply = self._validate(answer.get("content"), search, question, trace)
        except (ValueError, TypeError):
            event["status"] = "invalid_format"
            return self._invalid()
        event["status"] = reply.action
        return reply


class RulesOnly(SearchUseCase):
    async def _rules(self, query):
        # Только гибридная выдача по PDF, без обогащения из каталога.
        return await self.backend.rules(query, self.scope)


class TextRag(HybridRag):
    label = "text-rag"
    reference_limit = 0
    prompt = RAG_PROMPT.split("Для объектов вопроса на фото")[0] + (
        "Вместо фотографий доступен только текст OCR. Он может содержать ошибки. "
        "Не угадывайте внешний вид или содержимое нечитаемого фото. "
        "Оставьте component_ids пустым.\n" + RAG_PROMPT[RAG_PROMPT.index('{"action"') :]
    )

    def __init__(self, *args, ocr=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.ocr = ocr

    def search(self, scope):
        return RulesOnly(super().search(scope).backend, scope)

    async def _loop(self, question, trace, on_progress):
        readings = []
        for kind, data in (("context", question.context_photo), ("query", question.photo)):
            if not data:
                continue
            if self.ocr is None:
                raise ValueError("Для этого набора нужен OCR")
            start = perf_counter()
            event = {"type": "tool", "tool": "ocr", "input": kind, "status": "interrupted"}
            trace.append(event)
            try:
                text = await asyncio.to_thread(self.ocr, data)
                event.update(status="ok", text=text)
                readings.append((kind, text))
            except (OSError, SubprocessError, UnicodeError):
                event.update(status="error")
                return Reply("error", "Не удалось распознать текст.", reason="ocr")
            finally:
                event["elapsed_ms"] = round((perf_counter() - start) * 1000, 2)
        clean = replace(
            question,
            photo=None,
            context_photo=None,
            text=question.text.strip() or "Фото без подписи",
        )
        ocr_text = "\n".join(
            ("Фото вопроса" if kind == "query" else "Фото из истории")
            + " — "
            + (text[:1500] or "[текст не распознан]")
            for kind, text in reversed(readings)
        )
        return await self._generate(clean, trace, ocr_text)
