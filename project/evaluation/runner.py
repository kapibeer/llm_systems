"""Открытые сценарии. Разметка и исходные ответы в запрос не попадают."""

import hashlib
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Protocol

from domain.entities.dialog import Question, Reply
from evaluation.dataset import DATASET, load_cases
from infrastructure.config.settings import DATA, LOCAL, ROOT
from usecases.agent import MAX_STEPS, PHOTO_PROMPT, PROMPT
from usecases.baseline import FOLDERS
from usecases.search import TOOL_SCHEMAS

__all__ = ["load_cases", "run_cases", "total_cost"]


class System(Protocol):
    async def ask(self, question: Question) -> Reply: ...


def sha(data: bytes):
    return hashlib.sha256(data).hexdigest()


def total_cost(calls):
    if any(call.cost_rub is None for call in calls):
        return None
    return round(sum(call.cost_rub for call in calls), 9)


async def run_cases(
    system: System, app, cases: dict[str, Question], directory: Path = LOCAL / "runs"
):
    start = perf_counter()
    now = datetime.now(UTC)
    directory.mkdir(exist_ok=True, parents=True)
    label = "dune" if app else "baseline"
    file = directory / f"{label}-{now:%Y%m%dT%H%M%S%fZ}.json"
    metadata = {
        "started_utc": now.isoformat(),
        "ids": list(cases),
        "split": "visible",
        "dataset_sha256": sha(DATASET.read_bytes()),
        "photo_sha256": {k: sha(q.photo) for k, q in cases.items() if q.photo},
        "context_photo_sha256": {
            k: sha(q.context_photo) for k, q in cases.items() if q.context_photo
        },
        "system": label,
        "lock_sha256": sha((ROOT / "uv.lock").read_bytes()),
        "corpus_sha256": {
            f"{folder}/{name}": sha((DATA.parent / folder / name).read_bytes())
            for folder in (("dune",) if app else FOLDERS)
            for name in (
                ("documents.json", "chunks.jsonl", "symbols.json")
                if app
                else ("documents.json", "chunks.jsonl")
            )
        },
    }
    if app:
        metadata.update(
            {
                "model": app.polza.settings.chat_model,
                "embedding_model": app.polza.settings.embedding_model if app.vectors else None,
                "temperature": 0,
                "seed": None,
                "max_steps": MAX_STEPS,
                "prompt": PROMPT,
                "photo_prompt": PHOTO_PROMPT,
                "tools": TOOL_SCHEMAS,
            }
        )
    else:
        metadata.update({"method": "BM25 top-1", "ocr": getattr(system.ocr, "name", None)})
    run = {"metadata": metadata, "results": {}}
    log = app.polza.calls if app else []
    first = len(log)
    for key, question in cases.items():
        before = len(log)
        t = perf_counter()
        reply = await system.ask(question)
        calls = log[before:]
        result = {
            **asdict(reply),
            "elapsed_ms": round((perf_counter() - t) * 1000, 3),
            "api": [asdict(call) for call in calls],
            "cost_rub": total_cost(calls),
        }
        run["results"][key] = result
        run["elapsed_ms"] = round((perf_counter() - start) * 1000)
        run["cost_rub"] = total_cost(log[first:])
        file.write_text(json.dumps(run, ensure_ascii=False, indent=2))
        print(key, reply.action, result["elapsed_ms"], "мс", reply.reason or "", flush=True)
        if reply.reason in ("http_401", "http_402", "http_403"):
            break
    return file
