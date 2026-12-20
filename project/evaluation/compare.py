"""Сравнить один или несколько прогонов на общих вопросах без вызовов API."""

import argparse
import json
from pathlib import Path
from statistics import mean

from evaluation.dashboard import quantile
from evaluation.dataset import CANARY
from evaluation.judge import summarize
from evaluation.report import merge_grades, report_data


def runs(paths, canary=False, *, current_rubric=False):
    results = []
    for path in paths:
        data = report_data(path, current_rubric=current_rubric)
        if len(data["rows"]) != data["total"]:
            raise ValueError(f"Неполный прогон {path.name}")
        grades = {}
        # При сравнении по обновлённым критериям обе версии оценивает один судья.
        # Старые ручные оценки остаются для калибровки.
        prefix = path.stem
        if current_rubric and data["dataset_sha256"] != data["rubric_sha256"]:
            prefix += "-current"
        for label in ("ratings", "judge-all"):
            file = path.with_name(f"{prefix}-{label}.json")
            if file.exists():
                grades[label] = file
        if current_rubric and "judge-all" in grades:
            meta = json.loads(grades["judge-all"].read_text())["metadata"]
            data["judge"] = (meta["model"], meta["prompt"])
            if meta.get("rubric_sha256") != data["rubric_sha256"]:
                raise ValueError("Пересчитайте оценки судьи по текущим критериям")
        scores = merge_grades(
            data, None if current_rubric else grades.get("ratings"), grades.get("judge-all")
        )
        if current_rubric and "ratings" in grades:
            for key, grade in merge_grades(data, ratings=grades["ratings"]).items():
                if "M05" in grade:
                    scores.setdefault(key, {})["M05"] = grade["M05"]
        rows = {r["id"]: r for r in data["rows"]}
        if canary:
            if data["split"] != "visible" or not set(CANARY) <= rows.keys():
                raise ValueError("В прогоне нет всех 20 вопросов canary")
            rows = {k: rows[k] for k in CANARY}
        results.append((data, rows, scores))
    return results


def compare(baseline, candidate, *, canary=False, current_rubric=False):
    a = runs(baseline, canary, current_rubric=current_rubric)
    b = runs(candidate, canary, current_rubric=current_rubric)
    if not a or not b:
        raise ValueError("Нужны обе серии прогонов")
    split = a[0][0]["split"]
    ids = set(a[0][1])
    if any(data["split"] != split or rows.keys() != ids for data, rows, _ in a + b):
        raise ValueError("Для сравнения нужны одни и те же вопросы")
    if len({(data["input_policy"], data["rubric_sha256"]) for data, _, _ in a + b}) > 1:
        raise ValueError("Различаются версия набора или входные данные. Повторите оба прогона.")
    if current_rubric and len({data.get("judge") for data, _, _ in a + b}) > 1:
        raise ValueError("Оценки судьи отсутствуют или версии судьи различаются")
    changed = sorted(k for k in ids if len({tuple(rows[k]["photos"]) for _, rows, _ in a + b}) > 1)
    if changed:
        if not current_rubric or canary or len(changed) == len(ids):
            raise ValueError("Разные фото в сравниваемых прогонах")
        ids.difference_update(changed)
        for _, rows, _ in a + b:
            for k in changed:
                del rows[k]
    if len({data["run"] for data, _, _ in a + b}) != len(a + b):
        raise ValueError("Один и тот же прогон передан несколько раз")

    def series(group):
        if len({data["system"] for data, _, _ in group}) != 1:
            raise ValueError("В одной серии разные системы или модели")
        values = []
        for _, rows, grades in group:
            line = {k: v["percent"] for k, v in summarize(rows.values(), grades).items()}
            samples = [r["result"] for r in rows.values()]
            costs = [r["cost_rub"] for r in samples]
            line["rub_per_request"] = round(mean(costs), 6) if None not in costs else None
            dollars = [r.get("cost_usd", 0) for r in samples]
            line["usd_per_request"] = round(mean(dollars), 6) if None not in dollars else None
            line["p95_ms"] = quantile([r["elapsed_ms"] for r in samples], 0.95)
            lengths = [len(r["text"]) for r in samples if r["action"] == "answer"]
            line["answer_chars"] = round(mean(lengths), 2) if lengths else None
            values.append(line)
        changes = sorted(
            k for k in ids if len({rows[k]["result"]["action"] for _, rows, _ in group}) > 1
        )
        return {
            "system": group[0][0]["system"],
            "runs": len(group),
            "different_actions": changes,
            "metrics": {k: interval([r[k] for r in values]) for k in values[0]},
        }

    def interval(vals):
        if None in vals:
            return None
        return {"mean": round(mean(vals), 6), "min": min(vals), "max": max(vals)}

    first, second = series(a), series(b)
    delta = {}
    for k, value in first["metrics"].items():
        other = second["metrics"][k]
        if value is not None and other is not None:
            delta[k] = round(other["mean"] - value["mean"], 6)
    result = {"split": split, "n": len(ids), "baseline": first, "candidate": second, "delta": delta}
    if changed:
        result["excluded_changed_photos"] = changed
    if canary:
        m1, m5 = second["metrics"]["M01"], second["metrics"]["M05"]
        ref = first["metrics"]["M01"]
        result["canary_pass"] = (
            m1["min"] >= max(85, ref["mean"] - 5) and m5["min"] >= 95 if m1 and m5 and ref else None
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", nargs="+", required=True, type=Path)
    parser.add_argument("--candidate", nargs="+", required=True, type=Path)
    parser.add_argument("--canary", action="store_true")
    parser.add_argument(
        "--current-rubric",
        action="store_true",
        help="Сравнить по текущей разметке на одинаковых входах",
    )
    args = parser.parse_args()
    try:
        result = compare(
            args.baseline, args.candidate, canary=args.canary, current_rubric=args.current_rubric
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.canary and result["canary_pass"] is not True:
        raise SystemExit("Для canary не хватает оценок или не пройден порог")


if __name__ == "__main__":
    main()
