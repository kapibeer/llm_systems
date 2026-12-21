"""Метрики сохранённого прогона. Только --execute включает платную оценку."""

import argparse
import asyncio
import base64
import hashlib
import json
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from domain.entities.errors import ProviderError
from evaluation.dataset import allowed_actions, photo_path
from evaluation.report import report_data
from infrastructure.clients.models import ModelClient
from infrastructure.config.settings import DATA, Settings

MODEL = "gpt-5.4"
PROMPT = Path(__file__).with_name("judge_prompt.txt").read_text()
V2 = Path(__file__).with_name("judge_v2.txt").read_text()
GROUND = Path(__file__).with_name("groundedness.txt").read_text()
PARTS = json.loads(Path(__file__).with_name("calibration.json").read_text())


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    score: int = Field(ge=0, le=1)
    reason: str = Field(min_length=1, max_length=600)


class EvidenceVerdict(Verdict):
    reason: str = Field(min_length=1, max_length=4000)


def select(data, ids=None):
    rows = {r["id"]: r for r in data["rows"] if r["metrics"].get("M01", False) is None}
    if ids is None:
        return list(rows.values())
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= rows.keys():
        raise ValueError("Укажите уникальные ID из прогона, которым требуется оценка M01")
    return [rows[k] for k in ids]


def reference_pages():
    pages = defaultdict(list)
    for path in DATA.glob("*/chunks.jsonl"):
        for line in path.read_text().splitlines():
            chunk = json.loads(line)
            pages[chunk["document_id"], chunk["page"]].append((chunk["order"], chunk["text"]))
    return {k: "\n".join(t for _, t in sorted(v)) for k, v in pages.items()}


def messages(row, pages, prompt=PROMPT):
    ref = row["ref"]
    content = []
    for field, label in (
        ("Context_image_paths", "Фото из истории"),
        ("Image_paths", "Фото вопроса"),
    ):
        if ref[field]:
            photo = photo_path(ref[field]).read_bytes()
            mime = "image/png" if photo.startswith(b"\x89PNG") else "image/jpeg"
            url = f"data:{mime};base64," + base64.b64encode(photo).decode()
            content.extend(
                [{"type": "text", "text": label}, {"type": "image_url", "image_url": {"url": url}}]
            )
    if prompt == GROUND:
        result = row["result"]
        cited = {cid for c in result["citations"] for cid in c["citation_ids"]}
        chunks = {
            chunk["citation_id"]: chunk["text"]
            for event in result["trace"]
            if event["type"] == "tool" and event.get("status") == "ok"
            for chunk in (event.get("output") or {}).get("rules", [])
            if chunk["citation_id"] in cited
        }
        if not cited or chunks.keys() != cited:
            raise ValueError(f"{row['id']}: неполный трейс источников")
        facts = {
            "Game": ref["Game"],
            "Query": ref["Query"],
            "history": result.get("input", {}).get("history", ref["Conversation_history"]),
            "candidate": result["text"],
            "evidence": chunks,
        }
    else:
        facts = reference_facts(row, pages)
    content.append({"type": "text", "text": json.dumps(facts, ensure_ascii=False)})
    return [{"role": "system", "content": prompt}, {"role": "user", "content": content}]


def reference_facts(row, pages):
    ref = row["ref"]
    facts = {
        key: ref[key]
        for key in (
            "Game",
            "Conversation_history",
            "Query",
            "Expected_action",
            "Expected_response",
            "Missing_information",
            "Clarification_criteria",
        )
    }
    if row["result"].get("input"):
        facts["Conversation_history"] = row["result"]["input"]["history"]
    action = row["result"]["action"]
    facts["Allowed_actions"] = allowed_actions(ref)
    facts["candidate_action"] = action
    if action == "answer":
        facts.pop("Missing_information")
        facts.pop("Clarification_criteria")
        if ref.get("Answer_criteria"):
            facts["Answer_criteria"] = ref["Answer_criteria"]
        if ref["Expected_action"] == "clarify":
            facts["Expected_response"] = ref["Answer_criteria"]
    facts["candidate"] = row["result"]["text"]
    # Одна и та же страница может входить в несколько полных наборов M02.
    unique_pages = {
        (item["document_id"], item["page"]): item
        for group in [row["expected"], *row.get("alternatives", [])]
        for item in group
    }
    facts["rules"] = [
        {
            "document": item["title"],
            "page": item["page"],
            "text": pages[item["document_id"], item["page"]],
        }
        for item in unique_pages.values()
    ]
    return facts


def save(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def update_cost(record):
    # A connection failure before sending the request has no token usage.
    calls = [c for c in record["calls"] if c["status"] not in ("ConnectError", "ConnectTimeout")]
    for field in ("cost_rub", "cost_usd"):
        costs = [c.get(field) for c in calls]
        record[field] = None if None in costs else round(sum(costs), 9)


def judge_inputs(rows, pages, prompt):
    # The balanced variant routes by the action actually taken, never by the grade.
    return {
        r["id"]: messages(
            r,
            pages,
            prompt
            if prompt != "balanced"
            else (V2 if r["result"]["action"] == "clarify" else PROMPT),
        )
        for r in rows
    }


async def evaluate(client, data, rows, pages, output, concurrency=1, *, prompt=PROMPT):
    metric = "groundedness" if prompt == GROUND else "M01"
    model = client.settings.chat_model
    inputs = judge_inputs(rows, pages, prompt)
    metadata = {
        "run": data["run"],
        "rubric_sha256": data.get("rubric_sha256"),
        "model": model,
        "temperature": 0,
        "prompt": prompt,
        "ids": list(inputs),
        "inputs_sha256": hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest(),
    }
    if prompt == "balanced":
        metadata["prompts"] = {"answer": PROMPT, "clarify": V2}
    record = {"metadata": metadata, "grades": {}, "calls": [], "errors": {}}
    if output.exists():
        record = json.loads(output.read_text())
        if record["metadata"] != metadata:
            raise ValueError("Изменились данные или модель. Задайте другое имя через --output")
        record.pop("metrics", None)  # При возобновлении итог пересчитаем после новых оценок.
    if not 1 <= concurrency <= 3:
        raise ValueError("Одновременно можно оценивать от 1 до 3 вопросов")
    limit = asyncio.Semaphore(concurrency)
    stop = asyncio.Event()

    async def grade(key, payload, calls):
        before = len(calls)
        try:
            response = await client.chat(payload, [])
            schema = EvidenceVerdict if prompt == GROUND else Verdict
            verdict = schema.model_validate_json(response.get("content") or "")
            record["grades"][key] = {metric: verdict.score, "comment": verdict.reason}
            record["errors"].pop(key, None)
            print(key, verdict.score, verdict.reason, flush=True)
        except (ValidationError, ProviderError, TypeError) as exc:
            code = str(exc) if isinstance(exc, ProviderError) else "invalid_verdict"
            record["errors"][key] = code
            print(key, code, flush=True)
            stop.set()
        finally:
            record["calls"].extend({"id": key, **asdict(c)} for c in calls[before:])
            update_cost(record)
            save(output, record)

    async def check(key, payload):
        async with limit:
            if stop.is_set() or key in record["grades"]:
                return
            with client.request_calls() if concurrency > 1 else nullcontext(client.calls) as calls:
                await grade(key, payload, calls)

    await asyncio.gather(*(check(key, payload) for key, payload in inputs.items()))
    return record


def summarize(rows, grades):
    """По полному прогону учитываем и автоматические нули за неверное действие."""

    def aggregate(key, subset):
        correct = scored = pending = 0
        for row in subset:
            if key not in row["metrics"]:
                continue
            value = row["metrics"][key]
            if value is None:
                value = grades.get(row["id"], {}).get(key)
            if value is None:
                pending += 1
            elif isinstance(value, list):  # M03 и M07 считаем по попыткам.
                correct += value[0]
                scored += value[1]
            else:
                correct += value
                scored += 1
        return {
            "correct": correct,
            "scored": scored,
            "pending": pending,
            "total": scored + pending,
            "percent": round(100 * correct / scored, 2) if scored and not pending else None,
        }

    metrics = {
        key: aggregate(key, rows)
        for key in ("M01", "M02", "M02_answered", "M03", "M04", "M05", "M06", "M07")
    }
    metrics["clarification"] = aggregate(
        "M01", (r for r in rows if r["ref"]["Expected_action"] == "clarify")
    )
    return metrics


def print_metrics(metrics):
    for key, stats in metrics.items():
        label = "M01 (вопросы с недостающими данными)" if key == "clarification" else key
        if stats["pending"]:
            value = f"нет оценки для {stats['pending']} из {stats['total']}"
        elif not stats["total"]:
            value = "нет примеров"
        else:
            value = f"{stats['correct']}/{stats['total']} ({stats['percent']:.2f} %)"
        print(f"{label}: {value}")


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ids", nargs="+")
    group.add_argument("--split", choices=PARTS)
    parser.add_argument(
        "--mode", choices=("v1", "v2", "balanced", "groundedness"), default="balanced"
    )
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--concurrency", type=int, choices=range(1, 4), default=1)
    parser.add_argument("--execute", action="store_true", help="Разрешить платные запросы к OpenAI")
    parser.add_argument("--output", help="Имя JSON рядом с прогоном")
    parser.add_argument(
        "--current-rubric", action="store_true", help="Оценить старые ответы по текущей разметке"
    )
    args = parser.parse_args()
    data = report_data(args.run, current_rubric=args.current_rubric)
    ids = PARTS[args.split] if args.split else args.ids
    prompt = {"v1": PROMPT, "v2": V2, "balanced": "balanced", "groundedness": GROUND}[args.mode]
    if prompt == GROUND:
        rows = [
            r
            for r in data["rows"]
            if r["result"]["action"] == "answer" and (ids is None or r["id"] in ids)
        ]
    else:
        rows = select(data, ids)
    scope = rows if ids is not None else data["rows"]
    label = args.split or ("subset" if args.ids else "all")
    prefix = args.run.stem + ("-current" if data["rubric_sha256"] != data["dataset_sha256"] else "")
    if args.mode != "v1":
        label = args.mode + "-" + label
    output = args.run.with_name(args.output or f"{prefix}-judge-{label}.json")
    if output.suffix != ".json" or output.resolve() == args.run.resolve():
        parser.error("Нужен отдельный JSON")
    pages = {} if prompt == GROUND else reference_pages()
    print(args.mode, len(rows), "из", len(scope), "·", args.model)
    if not args.execute or not rows:
        judge_inputs(rows, pages, prompt)
        if prompt != GROUND:
            print_metrics(summarize(scope, {}))
        print("Без обращения к API")
        return
    client = ModelClient(
        Settings.load().model_copy(update={"chat_model": args.model, "reasoning_effort": "none"})
    )
    try:
        record = await evaluate(
            client, data, rows, pages, output, concurrency=args.concurrency, prompt=prompt
        )
        if prompt == GROUND:
            correct = sum(g["groundedness"] for g in record["grades"].values())
            print("Подтверждено", correct, "из", len(record["grades"]), "оценено для", len(rows))
        else:
            record["metrics"] = summarize(scope, record["grades"])
            print_metrics(record["metrics"])
        save(output, record)
        print(output)
        print(
            "Оценка стоимости судьи, $",
            record["cost_usd"] if record["cost_usd"] is not None else "нет данных",
        )
        if record["errors"]:
            raise SystemExit(1)
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())
