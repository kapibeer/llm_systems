"""Сравнение M01 с ручной оценкой агента или с разметкой 30 + 20 примеров baseline."""

import argparse
import json
from pathlib import Path

from evaluation.judge import PARTS, select
from evaluation.report import read_grades, report_data, write_report


def form(data, run):
    ids = PARTS["tune"] + PARTS["check"]
    if len(set(ids)) != 50 or len(PARTS["tune"]) != 30:
        raise ValueError("Нужны 30 + 20 разных ID")
    data["rows"] = select(data, sorted(ids))
    data["review"] = {"key": "human-calibration-v1"}
    return write_report(data, run.with_name(run.stem + "-calibration-ratings.json"))


def agent_agreement(data, human_path, judge_path, ids=None):
    """Только реальные пары M01. Автоматические нули не повышают согласие."""
    return agreement(data, human_path, read_grades(data, judge_path), ids)


def agreement(data, human_path, judge_grades, ids=None):
    if (json.loads(human_path.read_text()).get("review") or {}).get("key") != "agent-human-v1":
        raise ValueError("Нужны оценки человека из формы агента")
    human_grades = read_grades(data, human_path)
    keys = sorted(judge_grades if ids is None else ids)
    pairs = {}
    for key in keys:
        a = human_grades.get(key, {}).get("M01")
        b = judge_grades.get(key, {}).get("M01")
        if a is None or b is None:
            raise ValueError(f"Нет пары оценок M01 для {key}")
        pairs[key] = (a, b)
    if not pairs:
        raise ValueError("Нет пар оценок M01")
    diff = [k for k, (a, b) in pairs.items() if a != b]
    errors = sum(a == 0 for a, b in pairs.values())
    caught = sum(a == b == 0 for a, b in pairs.values())
    rejected = sum(b == 0 for a, b in pairs.values())
    n = len(pairs)
    expected = (errors * rejected + (n - errors) * (n - rejected)) / (n * n)
    observed = (n - len(diff)) / n
    return {
        "n": len(pairs),
        "false_rejections": rejected - caught,
        "missed_errors": errors - caught,
        "error_precision": caught / rejected if rejected else None,
        "kappa": (observed - expected) / (1 - expected) if expected != 1 else None,
        "matches": len(pairs) - len(diff),
        "agreement": (len(pairs) - len(diff)) / len(pairs),
        "human_errors": errors,
        "error_recall": caught / errors if errors else None,
        "disagreements": diff,
    }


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
    parser.add_argument("--current-rubric", action="store_true")
    args = parser.parse_args()
    source = report_data(args.run, current_rubric=args.current_rubric)
    if (
        args.human
        and args.judge
        and (json.loads(args.human.read_text()).get("review") or {}).get("key") == "agent-human-v1"
    ):
        print(
            json.dumps(
                agent_agreement(source, args.human, args.judge), ensure_ascii=False, indent=2
            )
        )
    elif args.human and args.judge:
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
