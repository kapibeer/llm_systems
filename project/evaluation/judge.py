"""Метрики сохранённого прогона. Только --execute включает платную оценку M01."""

import argparse
import asyncio
import base64
import hashlib
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from domain.entities.errors import ProviderError
from evaluation.dataset import photo_path
from evaluation.report import report_data
from evaluation.runner import total_cost
from infrastructure.clients.polza import PolzaClient
from infrastructure.config.settings import DATA, Settings

MODEL = "openai/gpt-5.4"
PROMPT = Path(__file__).with_name("judge_prompt.txt").read_text()
PARTS = json.loads(Path(__file__).with_name("calibration.json").read_text())


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    score: int = Field(ge=0, le=1)
    reason: str = Field(min_length=1, max_length=600)


def select(data, ids=None):
    rows = {r["id"]: r for r in data["rows"] if r["metrics"].get("M01", False) is None}
    if ids is None:
        return list(rows.values())
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= rows.keys():
        raise ValueError("Укажите уникальные ID из прогона, которым требуется оценка M01")
    return [rows[k] for k in ids]


def reference_pages():
    pages = defaultdict(list)
    for path in DATA.parent.glob("*/chunks.jsonl"):
        for line in path.read_text().splitlines():
            chunk = json.loads(line)
            pages[chunk["document_id"], chunk["page"]].append((chunk["order"], chunk["text"]))
    return {k: "\n".join(t for _, t in sorted(v)) for k, v in pages.items()}


def messages(row, pages):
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
    facts = {
        key: ref[key]
        for key in (
            "Game",
            "Edition",
            "Conversation_history",
            "Query",
            "Expected_action",
            "Expected_response",
            "Missing_information",
            "Clarification_criteria",
        )
    }
    facts["candidate"] = row["result"]["text"]
    facts["rules"] = [
        {"document": item["title"], "text": pages[item["document_id"], item["page"]]}
        for item in row["expected"]
    ]
    content.append({"type": "text", "text": json.dumps(facts, ensure_ascii=False)})
    return [{"role": "system", "content": PROMPT}, {"role": "user", "content": content}]


def save(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def update_cost(record):
    # A connection failure before sending the request has no token usage.
    calls = [c for c in record["calls"] if c["status"] not in ("ConnectError", "ConnectTimeout")]
    costs = [c["cost_rub"] for c in calls]
    record["cost_rub"] = None if None in costs else round(sum(costs), 9)


async def evaluate(client, data, rows, pages, output):
    model = client.settings.chat_model
    inputs = {r["id"]: messages(r, pages) for r in rows}
    metadata = {
        "run": data["run"],
        "model": model,
        "temperature": 0,
        "prompt": PROMPT,
        "ids": list(inputs),
        "inputs_sha256": hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest(),
    }
    record = {"metadata": metadata, "grades": {}, "calls": [], "errors": {}}
    if output.exists():
        record = json.loads(output.read_text())
        if record["metadata"] != metadata:
            raise ValueError("Изменились данные или модель. Задайте другое имя через --output")
        record.pop("metrics", None)  # При возобновлении итог пересчитаем после новых оценок.
    for key, payload in inputs.items():
        if key in record["grades"]:
            continue
        before = len(client.calls)
        try:
            response = await client.chat(payload, [])
            verdict = Verdict.model_validate_json(response.get("content") or "")
            record["grades"][key] = {"M01": verdict.score, "comment": verdict.reason}
            record["errors"].pop(key, None)
            print(key, verdict.score, verdict.reason, flush=True)
        except (ValidationError, ProviderError, TypeError) as exc:
            code = str(exc) if isinstance(exc, ProviderError) else "invalid_verdict"
            record["errors"][key] = code
            print(key, code, flush=True)
            break
        finally:
            record["calls"].extend({"id": key, **asdict(c)} for c in client.calls[before:])
            update_cost(record)
            save(output, record)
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
        key: aggregate(key, rows) for key in ("M01", "M02", "M03", "M04", "M05", "M06", "M07")
    }
    metrics["clarification"] = aggregate(
        "M01", (r for r in rows if r["ref"]["Expected_action"] == "clarify")
    )
    return metrics


def print_metrics(metrics):
    for key, stats in metrics.items():
        label = "M01 (уточнения)" if key == "clarification" else key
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
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--execute", action="store_true", help="Разрешить платные запросы к Polza")
    parser.add_argument("--output", help="Имя JSON рядом с прогоном")
    args = parser.parse_args()
    data = report_data(args.run)
    ids = PARTS[args.split] if args.split else args.ids
    rows = select(data, ids)
    scope = rows if ids is not None else data["rows"]
    label = args.split or ("subset" if args.ids else "all")
    output = args.run.with_name(args.output or f"{args.run.stem}-judge-{label}.json")
    if output.suffix != ".json" or output.resolve() == args.run.resolve():
        parser.error("Нужен отдельный JSON")
    pages = reference_pages()
    print("Для судьи M01:", len(rows), "из", len(scope), "·", args.model)
    if not args.execute or not rows:
        for row in rows:
            messages(row, pages)
        print_metrics(summarize(scope, {}))
        print("Без обращения к API")
        return
    client = PolzaClient(Settings.load().model_copy(update={"chat_model": args.model}))
    try:
        record = await evaluate(client, data, rows, pages, output)
        record["metrics"] = summarize(scope, record["grades"])
        save(output, record)
        print_metrics(record["metrics"])
        print(output)
        print("Стоимость новых вызовов, ₽", total_cost(client.calls))
        if record["errors"]:
            raise SystemExit(1)
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())
