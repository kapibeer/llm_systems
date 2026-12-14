"""Однопроходный BM25. Доступны только пользовательские данные и фрагменты PDF."""

import json
from collections.abc import Callable
from pathlib import Path
from subprocess import SubprocessError
from time import perf_counter

from domain.entities.dialog import Question, Reply
from infrastructure.rag.retriever import KeywordIndex

FOLDERS = ("dune", "inis", "ticket_to_ride", "adventure_road")
GAMES = {
    "Дюна: Империя": "dune",
    "Иниш": "inis",
    "Ticket to Ride": "ticket_to_ride",
    "Дорога приключений": "adventure_road",
}
# Для дополнений доступны также правила соответствующей основной игры.
DOCUMENTS = {
    "Иниш": {"inis"},
    "Иниш: Немед": {"inis", "inis_nemed"},
    "Иниш: Сезоны": {"inis", "inis_seasons"},
    "Дорога приключений": {"adventure_road"},
    "Дорога приключений: Истоки": {"adventure_road_origins"},
    "Дорога приключений: Имя ветра": {"adventure_road", "adventure_road_name_of_the_wind"},
    "Дорога приключений: Архив Буресвета": {"adventure_road_stormlight_archive"},
    **{
        f"Ticket to Ride: {name}": {"ttr_" + slug}
        for name, slug in [
            ("Европа", "europe"),
            ("США", "usa"),
            ("Амстердам", "amsterdam"),
            ("Нидерланды", "netherlands"),
        ]
    },
}
DUNE_BASES = {"Дюна: Империя": "imperium", "Дюна: Империя. Восстание": "uprising"}
ADDONS = {
    "Кровные узы": "bloodlines",
    "Расцвет иксианцев": "rise_of_ix",
    "Бессмертие": "immortality",
}


class Baseline:
    def __init__(self, folder: Path, ocr: Callable[[bytes], str] | None):
        self.ocr = ocr
        self.docs = {}
        self.chunks = {}
        self.by_game = {}
        for game in FOLDERS:
            for doc in json.loads((folder / game / "documents.json").read_text()):
                self.docs[doc["id"]] = doc
            rows = [
                json.loads(line)
                for line in (folder / game / "chunks.jsonl").read_text().splitlines()
            ]
            self.by_game[game] = {row["id"] for row in rows}
            self.chunks.update({row["id"]: row for row in rows})
        self.index = KeywordIndex({key: (r["title"], r["text"]) for key, r in self.chunks.items()})

    def allowed(self, game, edition):
        keys = self.by_game[game]
        if game != "dune":
            docs = DOCUMENTS.get(edition, set())
            return {k for k in keys if self.chunks[k]["document_id"] in docs}
        if edition in ADDONS:
            return {k for k in keys if self.chunks[k]["document_id"] == ADDONS[edition]}
        name, *addons = edition.replace(" — ", " + ").split(" + ")
        if name not in DUNE_BASES or any(a not in ADDONS for a in addons):
            return set()
        excluded = set(ADDONS.values()) - {ADDONS[a] for a in addons}
        return {
            k
            for k in keys
            if DUNE_BASES[name] in self.chunks[k]["editions"]
            and self.chunks[k]["document_id"] not in excluded
            and not self.chunks[k].get("correction_id")
        }

    async def ask(self, question: Question) -> Reply:
        game = GAMES.get(question.game)
        if not question.game:
            return Reply("clarify", "Уточните название игры и редакцию.", reason="missing_game")
        if not game:
            return Reply("refuse", "В базе нет правил этой игры.", reason="unsupported")
        if not question.edition:
            return Reply("clarify", "В какую редакцию игры вы играете?", reason="missing_edition")
        allowed = self.allowed(game, question.edition)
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
                text = self.ocr(data)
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
        keys = self.index.search(query, allowed, limit=1)
        trace.append(
            {
                "type": "tool",
                "tool": "bm25",
                "status": "ok",
                "rule_ids": keys,
                "elapsed_ms": round((perf_counter() - start) * 1000, 2),
            }
        )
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
