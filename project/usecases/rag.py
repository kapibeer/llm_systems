"""One fixed retrieval round, followed by a single multimodal generation."""

import json

from domain.entities.dialog import Reply
from usecases.agent import PROMPT, Agent, messages_for

RAG_PROMPT = PROMPT.replace(
    "Сами выбирайте инструменты. Найдите правило по названию, описанию или эффекту. "
    "Если не хватает условия, прочитайте соседний фрагмент или уточните поиск.",
    "Поиск уже выполнен. Используйте только приложенные результаты поиска и материалы игрока.",
).replace("вызовите search_symbols и возьмите", "возьмите")


class HybridRag(Agent):
    label = "rag"
    prompt = RAG_PROMPT

    async def _loop(self, question, trace, on_progress):
        messages = messages_for(question, prompt=self.prompt)
        search = self.search(question.scope) if question.scope else None
        if search:
            # Give precedence to the current question, then the most recent dialogue.
            text = question.text.strip()[:350]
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
        event = self._model_event(trace, 1, "rag")
        answer = await self._chat(messages, [], event)
        try:
            reply = self._validate(answer.get("content"), search, question, trace)
        except (ValueError, TypeError):
            event["status"] = "invalid_format"
            return self._invalid()
        event["status"] = reply.action
        return reply
