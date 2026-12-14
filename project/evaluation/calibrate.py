"""Слепая разметка и сравнение M01 на фиксированных 30 + 20 ответах baseline."""

import argparse
import json
from pathlib import Path

from evaluation.judge import PARTS, select
from evaluation.report import report_data, write_report


def form(data, run):
    ids = PARTS["tune"] + PARTS["check"]
    if len(set(ids)) != 50 or len(PARTS["tune"]) != 30:
        raise ValueError("Нужны 30 + 20 разных ID")
    data["rows"] = select(data, sorted(ids))
    data["review"] = {"key": "human-calibration-v1"}
    return write_report(data, run.with_name(run.stem + "-calibration-ratings.json"))


def compare(data, human, judge, split):
    if (human.get("review") or {}).get("key") != "human-calibration-v1":
        raise ValueError("Нужен JSON ручной калибровки, оценки ИИ не подходят")
    if human["run"] != data["run"] or judge["metadata"]["run"] != data["run"]:
        raise ValueError("Разные прогоны")
    ids = PARTS[split]
    rows = select(data, ids)
    diff = []
    errors = missed = 0
    for row in rows:
        key = row["id"]
        a, b = (d["grades"].get(key, {}).get("M01") for d in (human, judge))
        if any(type(x) is not int or x not in (0, 1) for x in (a, b)):
            raise ValueError(f"Нет пары оценок M01 для {key}")
        if a != b:
            diff.append(key)
        errors += a == 0
        missed += a == 0 and b == 1
    return {
        "split": split,
        "n": len(rows),
        "agreement": (len(rows) - len(diff)) / len(rows),
        "human_errors": errors,
        "error_recall": (errors - missed) / errors if errors else None,
        "disagreements": diff,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--human", type=Path)
    parser.add_argument("--judge", type=Path)
    parser.add_argument("--split", choices=PARTS, default="tune")
    args = parser.parse_args()
    source = report_data(args.run)
    if args.human and args.judge:
        print(
            json.dumps(
                compare(
                    source,
                    json.loads(args.human.read_text()),
                    json.loads(args.judge.read_text()),
                    args.split,
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.human or args.judge:
        parser.error("Нужны обе разметки")
    else:
        print(form(source, args.run))
