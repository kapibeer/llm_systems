"""Reproduce the matched comparison, judge audit and short trace demo."""

import argparse
import hashlib
import json
from pathlib import Path

from evaluation.calibrate import agreement
from evaluation.dashboard import attempt_paths, summary
from evaluation.dataset import CONTROL, visible_rows
from evaluation.judge import GROUND, PROMPT, V2, judge_inputs, reference_pages, select
from evaluation.report import read_grades, report_data, source_score
from evaluation.submission import RUNS, checked_judge, checked_run, line
from infrastructure.telemetry import refusal_fields

NEW = RUNS.parent / "improvement"


def verified_scores(path, data, pages, prompt):
    record = json.loads(path.read_text())
    rows = (
        select(data)
        if prompt != GROUND
        else [r for r in data["rows"] if r["result"]["action"] == "answer"]
    )
    inputs = judge_inputs(rows, pages, prompt)
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    meta = record["metadata"]
    grades = read_grades(data, path)
    key = "groundedness" if prompt == GROUND else "M01"
    if (
        meta["inputs_sha256"] != digest
        or inputs.keys() != grades.keys()
        or meta["model"] != "gpt-5.4"
        or meta["temperature"] != 0
        or meta["prompt"] != prompt
        or record["errors"]
        or any(type(g.get(key)) is not int or g[key] not in (0, 1) for g in grades.values())
    ):
        raise ValueError(f"Изменилась оценка {path}")
    return grades


def calibration(data, pages):
    ratings = RUNS / "agent-ratings.json"
    original = RUNS / "agent-judge-all.json"
    trial = NEW / "agent-judge-v2.json"
    v1 = checked_judge(data, original, pages)[0]
    v2 = verified_scores(trial, data, pages, V2)
    balanced = {
        r["id"]: (v2 if r["result"]["action"] == "clarify" else v1)[r["id"]] for r in select(data)
    }
    parts = json.loads(Path(__file__).with_name("author_split.json").read_text())
    all_ids = parts["check"] + parts["tune"]
    if len(all_ids) != len(v1) or set(all_ids) != v1.keys():
        raise ValueError("Разбиение калибровки не совпадает с оценками")
    for label, grades in [("v1", v1), ("v2", v2), ("balanced", balanced)]:
        for name, ids in [*parts.items(), ("all", all_ids)]:
            stat = agreement(data, ratings, grades, ids)
            print(
                label,
                name,
                f"{stat['matches']}/{stat['n']}",
                "ложных отклонений",
                stat["false_rejections"],
                "пропусков",
                stat["missed_errors"],
                "κ",
                round(stat["kappa"], 3) if stat["kappa"] is not None else "—",
                stat["disagreements"],
            )
    evidence = verified_scores(NEW / "agent-groundedness.json", data, {}, GROUND)
    failed = sorted(k for k, g in evidence.items() if not g["groundedness"])
    print(
        "Подтверждено цитатами",
        len(evidence) - len(failed),
        "из",
        len(evidence),
        "на проверку",
        failed,
    )


def scores(rows, grades):
    return {
        r["id"]: r["metrics"]["M01"] if r["metrics"]["M01"] is not None else grades[r["id"]]["M01"]
        for r in rows
        if "M01" in r["metrics"]
    }


def compare():
    pages = reference_pages()
    ids = visible_rows()
    agent = checked_run(RUNS / "agent.json", ids)
    _, settings = checked_judge(agent, RUNS / "agent-judge-all.json", pages)
    points = {}
    for name, folder in [("baseline", RUNS), ("rag", NEW), ("agent", RUNS)]:
        path = folder / (name + ".json")
        final = checked_run(path, ids, agent)
        grades, config = checked_judge(final, folder / (name + "-judge-all.json"), pages)
        first = checked_run(attempt_paths(path)[0], ids, agent)
        if settings != config or judge_inputs(select(first), pages, PROMPT) != judge_inputs(
            select(final), pages, PROMPT
        ):
            raise ValueError("Судья или оцениваемые реплики изменились")
        rows = first["rows"]
        line(name, rows, grades)
        points[name] = scores(rows, grades)
        photo = [r for r in rows if any(r["photos"])]
        line(name + " фото", photo, grades)
        print(
            "Стоимость известных вызовов, $",
            round(sum(c.get("cost_usd") or 0 for r in rows for c in r["result"]["api"]), 6),
        )
        line(name + " 1", [r for r in rows if r["id"] in CONTROL], grades)
        for n in (2, 3):
            if name == "baseline":
                repeat = checked_run(folder / f"baseline-{n}.json", ids, agent)
                if judge_inputs(select(repeat), pages, PROMPT) != judge_inputs(
                    select(first), pages, PROMPT
                ):
                    raise ValueError("Повтор baseline отличается")
            else:
                d = folder / f"control_{n}"
                repeat = checked_run(d / (name + ".json"), CONTROL, agent)
                grades, config = checked_judge(repeat, d / (name + "-judge-all.json"), pages)
                if settings != config:
                    raise ValueError("Разные судьи")
            line(name + f" {n}", [r for r in repeat["rows"] if r["id"] in CONTROL], grades)
    for name in ("baseline", "rag"):
        print("Агент против", name)
        pairs = points["agent"]
        for delta in (1, -1):
            diff = sorted(k for k, v in pairs.items() if v - points[name][k] == delta)
            print(delta, len(diff), diff)
    attempts = summary(RUNS / "agent.json")["all_attempts"]
    print(
        {
            k: attempts[k]
            for k in (
                "n",
                "embedding_calls",
                "embedding_errors",
                "fallbacks",
                "api_calls",
                "api_errors",
                "tools",
                "tool_errors",
            )
        }
    )
    calibration(agent, pages)


def explain_refusal(result):
    trace = result["trace"]
    reason = result.get("reason")
    fields = refusal_fields(reason, trace)
    print(reason or "—", "·", fields["refusal_explanation"])
    status = {
        "hits": "есть результаты",
        "empty": "пустая выдача",
        "not_run": "не вызывался",
        "failed": "ошибка",
    }
    print(
        "Поиск —", status[fields["search_status"]], "· уникальных фрагментов", fields["rules_seen"]
    )
    if trace and trace[-1].get("missing_evidence"):
        print("Пояснение модели —", trace[-1]["missing_evidence"])


def refusals(path):
    rows = report_data(path)["rows"]
    refused = missed = extra = 0
    for row in rows:
        result = row["result"]
        expected = row["ref"]["Expected_action"]
        if result["action"] != "refuse":
            if expected == "refuse" and not row["metrics"]["M04"]:
                missed += 1
                print(row["id"], "ожидался отказ, получено", result["action"])
            continue
        refused += 1
        extra += 1 - row["metrics"]["M04"]
        print(row["id"], "· ожидается", expected, "·", result["input"]["text"])
        explain_refusal(result)
        if result.get("reason") == "no_evidence" and row["expected"]:
            hits = [
                rule
                for event in result["trace"]
                for rule in event.get("output", {}).get("rules", [])
            ]
            found = any(source_score(g, hits) for g in [row["expected"], *row["alternatives"]])
            print("Полный набор страниц в выдаче", "есть" if found else "не найден")
    print("Вопросов", len(rows), "· отказов", refused, "· лишних", extra, "· пропущено", missed)


def demo(key, run=None):
    paths = (
        [run]
        if run
        else [RUNS / "baseline.json", NEW / "rag.json", *attempt_paths(RUNS / "agent.json")]
    )
    for path in paths:
        raw = json.loads(path.read_text())
        r = raw["results"].get(key)
        if not r:
            continue
        print("\n", raw["metadata"]["system"], key, r["telemetry"]["trace_id"])
        print(r["input"]["history"], r["input"]["text"])
        for event in r["trace"]:
            print(
                event.get("step", ""),
                event.get("tool", "Модель"),
                event["status"],
                event.get("ms", ""),
                event.get("arguments", ""),
                event.get("rule_ids", [])[:4],
            )
        for call in r["api"]:
            if call["status"] != "ok":
                print(call["kind"], call["status"])
        for span in r["telemetry"]["spans"]:
            if span.get("fallback"):
                print(span["name"], "→", span["fallback"])
        print(r["action"], r["text"])
        if r["action"] == "refuse":
            explain_refusal(r)
        print(", ".join(f"{c['document']} · {c['page']}" for c in r["citations"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    view = parser.add_mutually_exclusive_group()
    view.add_argument("--trace", choices=visible_rows())
    view.add_argument("--refusals", action="store_true", help="Разобрать отказы по трейсам")
    parser.add_argument("--run", type=Path, help="Файл прогона для разбора")
    args = parser.parse_args()
    if args.trace:
        demo(args.trace, args.run)
    elif args.refusals:
        refusals(args.run or RUNS / "agent.json")
    elif args.run:
        parser.error("--run требует --trace или --refusals")
    else:
        compare()
