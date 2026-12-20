"""Однопроходный BM25. Доступны только пользовательские данные и фрагменты PDF."""

import json
from collections.abc import Callable
from pathlib import Path
from subprocess import SubprocessError
from time import perf_counter

from domain.catalog import ADDONS, GAME_IDS, GAMES, editions_for, parse_scope
from domain.entities.dialog import Question, Reply
from infrastructure.rag.retriever import KeywordIndex
from infrastructure.telemetry import capture, span


class Baseline:
    def __init__(self, folder: Path, ocr: Callable[[bytes], str] | None):
        self.ocr = ocr
        self.docs = {}
        self.chunks = {}
        self.by_game = {}
        for game in GAMES:
            for doc in json.loads((folder / game / "documents.json").read_text()):
                self.docs[doc["id"]] = doc
            rows = [
                json.loads(line)
                for line in (folder / game / "chunks.jsonl").read_text().splitlines()
            ]
            self.by_game[game] = {row["id"] for row in rows}
            self.chunks.update({row["id"]: row for row in rows})
        self.index = KeywordIndex({key: (r["title"], r["text"]) for key, r in self.chunks.items()})

    def allowed(self, game, edition, scope=None):
        legacy = scope is None
        scope = scope or parse_scope(GAMES[game], edition)
        if not scope:
            return set()
        if scope.only_addon:
            return {
                k for k in self.by_game[game] if self.chunks[k]["document_id"] == scope.only_addon
            }
        excluded = (
            ADDONS.keys() - set(scope.expansions or ())
            if legacy or scope.expansions is not None
            else set()
        )
        versions = editions_for(scope.edition)
        return {
            k
            for k in self.by_game[game]
            if not versions.isdisjoint(self.chunks[k]["editions"])
            and self.chunks[k]["document_id"] not in excluded
            and not self.chunks[k].get("correction_id")
        }

    async def ask(self, question: Question) -> Reply:
        game = GAME_IDS.get(question.game)
        if not question.game:
            return Reply("clarify", "Уточните название игры и редакцию.", reason="missing_game")
        if not game:
            return Reply("refuse", "В базе нет правил этой игры.", reason="unsupported")
        if not question.edition and question.scope is None:
            return Reply("clarify", "В какую редакцию игры вы играете?", reason="missing_edition")
        allowed = self.allowed(game, question.edition, question.scope)
        if not allowed:
            return Reply("refuse", "В базе нет правил этой редакции.", reason="unsupported")
        trace = []
        words = [question.history, question.text]
        for kind, data in (("context", question.context_photo), ("query", question.photo)):
            if not data:
                continue
            if self.ocr is None:
                raise ValueError("Для этого набора нужен OCR")
            start = perf_counter()
            event = {"type": "tool", "tool": "ocr", "input": kind}
            trace.append(event)
            try:
                with span("tool.ocr", field=kind, size=len(data)) as ocr:
                    text = self.ocr(data)
                    ocr.set_attribute("characters", len(text))
            except (OSError, SubprocessError, UnicodeError):
                event.update(status="error")
                return Reply(
                    "error", "Не удалось запустить распознавание текста.", reason="ocr", trace=trace
                )
            finally:
                event["elapsed_ms"] = round((perf_counter() - start) * 1000, 2)
            event.update(status="ok", text=text)
            words.append(text)
        query = " ".join(words).strip()
        start = perf_counter()
        with span("tool.bm25", candidates=len(allowed)) as search:
            keys = self.index.search(query, allowed, limit=1)
            search.set_attribute("rules", keys)
        trace.append(
            {
                "type": "tool",
                "tool": "bm25",
                "status": "ok",
                "rule_ids": keys,
                "elapsed_ms": round((perf_counter() - start) * 1000, 2),
            }
        )
        capture(trace[-1], query=query)
        if not keys:
            return Reply(
                "refuse", "Не нашёл подходящего фрагмента правил.", reason="no_match", trace=trace
            )
        hit = self.chunks[keys[0]]
        doc = self.docs[hit["document_id"]]
        source = {
            "document": doc["title"],
            "file": doc["file"],
            "page": hit["page"],
            "citation_ids": keys,
        }
        return Reply("answer", hit["text"], citations=[source], trace=trace)
