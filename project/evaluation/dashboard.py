"""Дашборд из локальных трейсов и журналов Telegram. Не вызывает модели."""

import argparse
import hashlib
import json
import math
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean

from evaluation.judge import summarize
from evaluation.report import report_data
from infrastructure.config.settings import LOCAL
from infrastructure.telemetry import api_fields


def quantile(values, q):
    return round(sorted(values)[math.ceil(q * len(values)) - 1], 3) if values else None


def percent(n, total):
    return round(n * 100 / total, 2) if total else None


def stats(records, *, now=None):
    rows = [
        r
        for r in records
        if r.get("channel") in {"eval", "telegram"} and r["action"] != "duplicate"
    ]
    actions = Counter(r["action"] for r in rows)
    times = [r["elapsed_ms"] for r in rows]
    costs = [r.get("cost_rub") for r in rows]
    dollars = [r.get("cost_usd", 0) for r in rows]
    steps = [r["steps"] for r in rows if "steps" in r]
    history = [r for r in rows if "history_size" in r]
    changes = [
        r["history_after"] - r["history_size"]
        for r in history
        if "history_after" in r and r["channel"] == "telegram"
    ]
    feedback = {
        (r["trace_id"], r["metric"]): r["value"] for r in records if r.get("channel") == "feedback"
    }
    checks = {
        int(datetime.fromisoformat(r["timestamp"]).timestamp()) // 60: r["ok"]
        for r in records
        if r.get("channel") == "health"
    }
    num_checks = 0
    if checks:
        last = int(now.timestamp()) // 60 - 1 if now else max(checks)
        num_checks = max(max(checks), last) - min(checks) + 1
    tools = sum(r.get("tools", 0) for r in rows)
    failures = sum(r.get("tool_errors", 0) for r in rows)
    attempts = sum(
        r.get("invalid_format", 0)
        + int(not r.get("invalid_format") or r.get("reason") != "invalid_format")
        for r in rows
    )
    result = {
        "n": len(rows),
        "valid_format_pct": percent(
            sum(actions[k] for k in ("refuse", "clarify", "answer")), attempts
        ),
        "timeouts": sum(
            r.get("reason")
            in {"timeout", "ConnectTimeout", "ReadTimeout", "WriteTimeout", "PoolTimeout"}
            for r in rows
        ),
        "actions": dict(actions),
        "e2e_p50_ms": quantile(times, 0.5),
        "e2e_p95_ms": quantile(times, 0.95),
        "refuse_pct": percent(actions["refuse"], len(rows)),
        "clarify_pct": percent(actions["clarify"], len(rows)),
        "error_pct": percent(actions["error"], len(rows)),
        "escalation_pct": percent(actions["escalate"], len(rows)),
        "tools": tools,
        "tool_errors_pct": percent(failures, tools),
        "format_errors": sum(r.get("invalid_format", 0) for r in rows),
        "steps_mean": round(mean(steps), 2) if steps else None,
        "steps_p95": quantile(steps, 0.95),
        "steps_max": max(steps, default=None),
        "rub_per_request": round(mean(costs), 6) if costs and None not in costs else None,
        "rub_total": round(sum(costs), 6) if costs and None not in costs else None,
        "usd_per_request": round(mean(dollars), 6) if dollars and None not in dollars else None,
        "usd_total": round(sum(dollars), 6) if dollars and None not in dollars else None,
        "memory_hit_pct": percent(sum(r["history_hit"] for r in history), len(history)),
        "memory_delta_bytes": round(mean(changes), 1) if changes else None,
        "evictions": sum(r.get("evicted", 0) for r in rows),
        "health_pct": percent(sum(checks.values()), num_checks),
    }
    for key in (
        "tool_errors",
        "api_calls",
        "api_errors",
        "embedding_calls",
        "embedding_errors",
        "fallbacks",
    ):
        result[key] = sum(r.get(key, 0) for r in rows)
    for name in ("api", "embedding"):
        result[name + "_errors_pct"] = percent(result[name + "_errors"], result[name + "_calls"])
    result["fallback_requests"] = sum(bool(r.get("fallbacks")) for r in rows)
    result["fallback_pct"] = percent(result["fallback_requests"], len(rows))
    for key in ["like", "solved"]:
        votes = [v for (_, k), v in feedback.items() if k == key]
        result[key + "_pct"] = percent(sum(votes), len(votes))
    for photo, label in [(True, "photo"), (False, "text")]:
        latencies = [r["elapsed_ms"] for r in rows if r.get("photo") == photo]
        result[label + "_p50_ms"] = quantile(latencies, 0.50)
        result[label + "_p95_ms"] = quantile(latencies, 0.95)
    return result


def events(path):
    if path.is_dir():
        return [
            json.loads(line)
            for p in sorted(path.glob("*.jsonl"))
            for line in p.read_text().splitlines()
            if line.strip()
        ]
    data = report_data(path)
    rows = []
    for row in data["rows"]:
        r = row["result"]
        record = r.get("telemetry", {}).copy()
        tools = [ev for ev in r["trace"] if ev["type"] == "tool"]
        record.update(
            **api_fields(r.get("api", [])),
            fallbacks=sum(s.get("fallback") == "bm25" for s in record.get("spans", [])),
            channel="eval",
            case_id=row["id"],
            action=r["action"],
            reason=r.get("reason"),
            cost_rub=r["cost_rub"],
            cost_usd=r.get("cost_usd", 0),
            elapsed_ms=r["elapsed_ms"],
            photo=bool(row["ref"]["Image_paths"] or row["ref"]["Context_image_paths"]),
            steps=sum(ev["type"] == "model" for ev in r["trace"]),
            tools=len(tools),
            tool_errors=sum(ev.get("status") != "ok" for ev in tools),
            invalid_format=sum(ev.get("status") == "invalid_format" for ev in r["trace"]),
        )
        rows.append(record)
    return rows


def attempt_paths(path):
    history = json.loads(path.read_text())["metadata"].get("attempt_history")
    if not history:
        return [path]
    paths = []
    for source in history["sources"]:
        original = (path.parent / source["file"]).resolve()
        if not original.is_relative_to(path.parent.resolve()) or original in paths:
            raise ValueError("Недопустимый путь к исходному прогону")
        if hashlib.sha256(original.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError("Изменился исходный прогон")
        paths.append(original)
    if not paths:
        raise ValueError("Нет исходных попыток")
    return paths


def summary(path):
    result = stats(events(path), now=datetime.now(UTC) if path.is_dir() else None)
    if path.is_file():
        data = report_data(path)
        paths = attempt_paths(path)
        if paths != [path]:
            result["all_attempts"] = stats([e for p in paths for e in events(p)])
            result["all_attempts"]["system"] = data["system"]
        result["planned"] = data["total"]
        result["system"] = data["system"]
        result["automatic"] = {
            k: v["percent"]
            for k, v in summarize(data["rows"], {}).items()
            if v["percent"] is not None
        }
    return result


def display(name, row):
    def val(k):
        return "—" if row.get(k) is None else str(row[k])

    print(f"\n{name}  ·  запросов {row['n']}  ·  {row.get('system', 'Telegram')}")
    for title, keys in [
        ("E2E, мс · P50 / P95", ["e2e_p50_ms", "e2e_p95_ms"]),
        ("Текст, мс · P50 / P95", ["text_p50_ms", "text_p95_ms"]),
        ("Фото, мс · P50 / P95", ["photo_p50_ms", "photo_p95_ms"]),
        ("₽ · на вопрос / всего", ["rub_per_request", "rub_total"]),
        ("OpenAI, $ · на вопрос / всего (оценка)", ["usd_per_request", "usd_total"]),
        ("Шаги модели · среднее / P95 / макс.", ["steps_mean", "steps_p95", "steps_max"]),
        ("Отказ / уточнение / эскалация, %", ["refuse_pct", "clarify_pct", "escalation_pct"]),
        ("Ошибки API / вызовы", ["api_errors", "api_calls"]),
        ("Ошибки эмбеддингов / вызовы", ["embedding_errors", "embedding_calls"]),
        ("Переходы на BM25 / доля запросов, %", ["fallbacks", "fallback_pct"]),
        ("Ошибки запросов / инструментов, %", ["error_pct", "tool_errors_pct"]),
        ("Валидный формат, % / тайм-ауты, шт.", ["valid_format_pct", "timeouts"]),
        (
            "История, % / прирост, байт / вытеснено",
            ["memory_hit_pct", "memory_delta_bytes", "evictions"],
        ),
        ("Доступность / полезно / решено сразу, %", ["health_pct", "like_pct", "solved_pct"]),
    ]:
        print(f"  {title:<42} {' / '.join(val(k) for k in keys)}")
    if row.get("planned", row["n"]) != row["n"]:
        print("  Прогон неполный, запланировано", row["planned"])
    if "automatic" in row:
        print("  " + "   ".join(f"{key} {v} %" for key, v in row["automatic"].items()))

    if "all_attempts" in row:
        display("Все попытки, включая повторы", row["all_attempts"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--trace", help="ID трейса или номер вопроса")
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    paths = args.paths or [LOCAL / "telemetry"]
    if any(not p.exists() for p in paths):
        parser.error("Нет журналов. Укажите файл прогона или запустите бота.")
    while True:
        if args.watch:
            print("\033[2J\033[H", end="")
        for path in paths:
            if args.trace:
                for source in attempt_paths(path) if path.is_file() else [path]:
                    show_trace(source, args.trace)
                continue
            row = summary(path)
            if args.json:
                print(json.dumps({"name": path.name, **row}, ensure_ascii=False))
            else:
                display(path.name, row)
        if not args.watch:
            break
        time.sleep(5)


def show_trace(path, key):
    for record in events(path):
        if key in (record.get("trace_id"), record.get("case_id")):
            if path.is_file():
                record = json.loads(path.read_text())["results"][record["case_id"]]
            print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
