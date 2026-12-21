"""Re-run the orchestrator using recorded model and tool outputs, with no API client."""

import json
from collections import deque
from dataclasses import asdict
from pathlib import Path

from app.bootstrap import create_app
from domain.catalog import family_for
from domain.entities.errors import ProviderError
from domain.entities.search import SearchResult
from evaluation.dataset import INPUT_POLICY
from evaluation.dataset import question as eval_question
from evaluation.report import report_data
from infrastructure.config.settings import DATA
from infrastructure.telemetry import digest
from usecases.agent import Agent
from usecases.baseline import Baseline
from usecases.rag import HybridRag, TextRag
from usecases.search import SearchUseCase


class InterruptedStep(Exception):
    """Тайм-аут всего запроса прервал работу инструмента."""


class Tape:
    def __init__(self, trace):
        self.events = deque(trace)

    def pop(self, kind):
        if not self.events or self.events[0]["type"] != kind:
            raise ValueError(f"Изменилась последовательность шагов перед {kind}")
        return self.events.popleft()

    async def chat(self, messages, tools):
        event = self.pop("model")
        if "input_hash" not in event:
            raise ValueError("В старом трейсе нет ответов модели для повтора")
        if event["input_hash"] != digest(json.dumps(messages, ensure_ascii=False, sort_keys=True)):
            raise ValueError(f"Изменился вход модели на шаге {event['step']}")
        if "response" not in event:
            if event["status"] == "interrupted":
                raise TimeoutError
            raise ProviderError(event["status"], event.get("retryable", False))
        return event["response"]


class RecordedSearch(SearchUseCase):
    def __init__(self, backend, scope, tape):
        super().__init__(backend, scope)
        self.tape = tape

    async def run(self, name, arguments):
        event = self.tape.pop("tool")
        if (event["tool"], event.get("arguments")) != (name, arguments):
            raise RuntimeError("Изменились инструмент или аргументы")
        if event.get("status") == "invalid_arguments":
            raise ValueError
        if event.get("status") in (None, "interrupted"):
            raise InterruptedStep
        if event.get("status") == "TimeoutError":
            raise TimeoutError
        if "output" not in event:
            raise ProviderError(event.get("status", "interrupted"), event.get("retryable", False))
        result = SearchResult.model_validate(event["output"])
        self.seen.update((r.citation_id, r) for r in result.rules)
        return result


class RecordedAgent(Agent):
    async def _loop(self, question, trace, on_progress):
        try:
            return await super()._loop(question, trace, on_progress)
        except InterruptedStep:
            raise TimeoutError from None

    def search(self, scope):
        return RecordedSearch(self.backend, scope, self.model)

    def final_step(self, step, elapsed):
        return self.model.events[0].get("final", False) if self.model.events else False


class RecordedRag(RecordedAgent, HybridRag):
    pass


class RecordedTextRag(RecordedAgent, TextRag):
    pass


async def replay(path: Path, ids=None):
    raw = json.loads(path.read_text())
    meta = raw["metadata"]
    baseline = meta.get("method") == "BM25 top-1"
    if meta.get("input_policy") != INPUT_POLICY:
        raise ValueError("Повтор не поддерживает этот формат входных данных")
    if not baseline and meta.get("agent_version", 0) < 10:
        raise ValueError("Повтор не поддерживает эту версию агента")
    report = report_data(path)
    keys = ids or list(raw["results"])
    if not keys or not set(keys) <= raw["results"].keys():
        raise ValueError("ID отсутствует в прогоне")
    # При повторе берём ту версию вопроса и фото, которую проверил report_data.
    refs = {r["id"]: r["ref"] for r in report["rows"]}
    async with create_app() as app:
        bm25 = Baseline(DATA, None) if baseline else None
        for key in keys:
            question = eval_question(refs[key])
            saved = raw["results"][key]
            tape = Tape(saved["trace"])
            if baseline or meta.get("system") == "text-rag":

                def ocr(_, tape=tape):
                    item = tape.pop("tool")
                    if item["tool"] != "ocr":
                        raise ValueError("Ожидался вызов OCR")
                    if item["status"] != "ok":
                        raise OSError
                    return item["text"]

            if baseline:
                bm25.ocr = ocr
                reply = await bm25.ask(question)
                for event in reply.trace:
                    if (
                        event["tool"] == "bm25"
                        and tape.pop("tool")["rule_ids"] != event["rule_ids"]
                    ):
                        raise ValueError(f"Изменилась выдача BM25 для {key}")
            else:
                db = app.games[family_for(question.scope.edition)] if question.scope else None
                implementation = {"rag": RecordedRag, "text-rag": RecordedTextRag}.get(
                    meta.get("system"), RecordedAgent
                )
                agent = implementation(tape, db, db.documents if db else {})
                if meta.get("system") == "text-rag":
                    agent.ocr = ocr
                agent.prompt = meta.get("prompt", agent.prompt)
                agent.photo_guidance = meta.get("photo_guidance", "")
                agent.version = meta["agent_version"]
                agent.group_rules = meta.get("group_rules", False)
                agent.compact_search = meta.get("compact_search", False)
                agent.catalog_only = meta.get("catalog_only", False)
                agent.show_editions = meta.get("show_editions", False)
                agent.reference_limit = meta.get("reference_limit", 0)
                reply = await agent.ask(question)
            actual = asdict(reply)
            if tape.events or any(
                actual[k] != saved[k]
                for k in ("action", "text", "reason", "component_ids", "citations")
            ):
                raise ValueError(f"Повтор не совпал с исходным прогоном для {key}")
    return len(keys)
