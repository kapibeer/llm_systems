"""Прогон выбранных сценариев. Разметка и исходные ответы в запрос не попадают."""

import asyncio
import hashlib
import json
from contextlib import nullcontext
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Protocol

from domain.catalog import CATALOG_FILE, GAMES
from domain.entities.dialog import Question, Reply
from evaluation.dataset import INPUT_POLICY, dataset_path
from infrastructure.config.settings import DATA, LOCAL, ROOT
from infrastructure.rag.retriever import VECTOR_TIMEOUT
from infrastructure.telemetry import request, result_fields, span
from usecases.agent import MAX_RULE_QUERIES, MAX_STEPS, REQUEST_TIMEOUT
from usecases.search import TOOL_SCHEMAS


class System(Protocol):
    async def ask(self, question: Question) -> Reply: ...


def sha(data: bytes):
    return hashlib.sha256(data).hexdigest()


def total_cost(calls):
    if any(call.cost_rub is None for call in calls):
        return None
    return round(sum(call.cost_rub for call in calls), 9)


async def run_cases(
    system: System,
    app,
    cases: dict[str, Question],
    directory: Path = LOCAL / "runs",
    *,
    split="visible",
    concurrency=1,
):
    if not 1 <= concurrency <= 3:
        raise ValueError("Одновременно можно запустить от 1 до 3 вопросов")
    start = perf_counter()
    now = datetime.now(UTC)
    directory.mkdir(exist_ok=True, parents=True)
    label = getattr(system, "label", "agent") if app else "baseline"
    prefix = label if split == "visible" else f"{label}-{split}"
    file = directory / f"{prefix}-{now:%Y%m%dT%H%M%S%fZ}.json"
    metadata = {
        "started_utc": now.isoformat(),
        "ids": list(cases),
        "split": split,
        "input_policy": INPUT_POLICY,
        "concurrency": concurrency,
        "dataset_sha256": sha(dataset_path(split).read_bytes()),
        "photo_sha256": {k: sha(q.photo) for k, q in cases.items() if q.photo},
        "context_photo_sha256": {
            k: sha(q.context_photo) for k, q in cases.items() if q.context_photo
        },
        "system": label,
        "lock_sha256": sha((ROOT / "uv.lock").read_bytes()),
        "catalog_sha256": sha(CATALOG_FILE.read_bytes()),
        "corpus_sha256": {
            f"{folder}/{name}": sha((DATA / folder / name).read_bytes())
            for folder in GAMES
            for name in (
                ("documents.json", "chunks.jsonl", "symbols.json")
                if app
                else ("documents.json", "chunks.jsonl")
            )
        },
    }
    if app:
        if label == "text-rag":
            metadata["ocr"] = getattr(system.ocr, "name", None)
        effort = app.client.settings.reasoning_effort
        metadata.update(
            {
                "model": app.client.settings.chat_model,
                "embedding_model": app.client.settings.embedding_model if app.indexes else None,
                "vector_games": [k for k, db in app.games.items() if db.vectors],
                "symbol_vector_games": [k for k, db in app.games.items() if db.symbol_vectors],
                "temperature": 0 if effort == "none" else None,
                "reasoning_effort": effort,
                "endpoint": "chat/completions" if effort == "none" else "responses",
                "max_output_tokens": 900 if effort == "none" else 2400,
                "reference_limit": system.reference_limit,
                "seed": None,
                "max_steps": 1 if label in ("rag", "text-rag") else MAX_STEPS,
                "max_rule_queries": 1 if label in ("rag", "text-rag") else MAX_RULE_QUERIES,
                "request_timeout_s": REQUEST_TIMEOUT,
                "prompt": system.prompt,
                "photo_guidance": system.photo_guidance,
                "agent_version": system.version,
                "group_rules": system.group_rules,
                "compact_search": getattr(system, "compact_search", False),
                "catalog_only": system.catalog_only,
                "show_editions": system.show_editions,
                "vector_timeout_s": VECTOR_TIMEOUT,
                "tools": [] if label in ("rag", "text-rag") else TOOL_SCHEMAS,
            }
        )
    else:
        metadata.update({"method": "BM25 top-1", "ocr": getattr(system.ocr, "name", None)})
    run = {"metadata": metadata, "results": {}}
    limit = asyncio.Semaphore(concurrency)
    stopped = False

    async def evaluate(key, question):
        nonlocal stopped
        async with limit:
            if stopped:
                return
            with (
                app.client.request_calls()
                if app and hasattr(app.client, "request_calls")
                else nullcontext([]) as calls
            ):
                result = await measure(key, question, calls)
            if result["reason"] in ("http_401", "http_402", "http_403", "insufficient_quota"):
                stopped = True
                run["stopped"] = result["reason"]
            run["results"][key] = result
            run["elapsed_ms"] = round((perf_counter() - start) * 1000)
            for field in ("cost_rub", "cost_usd"):
                costs = [r[field] for r in run["results"].values()]
                run[field] = None if None in costs else round(sum(costs), 9)
            tmp = file.with_suffix(".tmp")
            tmp.write_text(json.dumps(run, ensure_ascii=False, indent=2))
            tmp.replace(file)
            print(
                key,
                result["action"],
                result["elapsed_ms"],
                "мс",
                result["reason"] or "",
                flush=True,
            )

    async def measure(key, question, calls):
        with request(
            "eval", case_id=key, photo=bool(question.photo or question.context_photo)
        ) as record:
            with span(
                "state.read",
                history_chars=len(question.history),
                photo=bool(question.context_photo),
            ):
                record.update(
                    edition=question.edition,
                    history_hit=bool(question.history),
                    history_size=len(question.history.encode()),
                )
            t = perf_counter()
            reply = await system.ask(question)
            elapsed = round((perf_counter() - t) * 1000, 3)
            record.update(result_fields(reply, calls))
            with span("state.release", persisted=False):
                record["history_after"] = 0
        return {
            "input": {
                "text": question.text,
                "history": question.history,
                "game": question.game,
                "edition": question.edition,
                "scope": question.scope.model_dump() if question.scope else None,
            },
            **asdict(reply),
            "elapsed_ms": elapsed,
            "telemetry": record,
            "api": [asdict(call) for call in calls],
            "cost_rub": record["cost_rub"],
            "cost_usd": record["cost_usd"],
        }

    await asyncio.gather(*(evaluate(k, q) for k, q in cases.items()))
    return file
