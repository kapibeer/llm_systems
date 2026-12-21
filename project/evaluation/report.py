"""Проверка сохранённого прогона и подготовка данных для ручной оценки."""

import hashlib
import json
import math
import re
from pathlib import Path

from domain.catalog import CATALOG
from evaluation.dataset import (
    CONTROL,
    INPUT_POLICY,
    allowed_actions,
    dataset_path,
    photo_path,
    rows_for,
    visible_rows,
)
from infrastructure.config.settings import DATA, ROOT
from infrastructure.pages import prepare_photo


def source_score(expected, cited):
    """M02. Нужны все эталонные страницы именно соответствующих PDF."""
    required = {(s["document_id"], s["page"]) for s in expected}
    actual = {(s["document_id"], s["page"]) for s in cited}
    return int(bool(required) and required <= actual)


def automatic(row, result, expected=(), *, alternatives=()):
    action = result["action"]
    target = row["Expected_action"]
    answer = action == "answer"
    allowed = allowed_actions(row)
    matches = action in allowed
    metrics = {"M04": int(matches)}
    if target == "refuse":
        metrics["M05"] = None if matches else 0
    else:
        metrics["M01"] = None if matches else 0
    if answer:
        metrics["M02_answered"] = max(
            source_score(group, result.get("sources", [])) for group in (expected, *alternatives)
        )
    # Знаменатель основной метрики задаёт разметка, независимо от действия системы.
    if allowed == ["answer"]:
        metrics["M02"] = metrics.get("M02_answered", 0)
    if row["M06_applicable"] == "true":
        expected = set(json.loads(row["Expected_component_ids"]))
        if not expected:
            raise ValueError(f"Пустой эталон M06 для {row['Id']}")
        metrics["M06"] = int(set(result["component_ids"]) == expected)
    trace = result["trace"]
    tools = [e for e in trace if e["type"] == "tool"]
    invalid = sum(e.get("status") == "invalid_format" for e in trace)
    valid = action in {"answer", "clarify", "refuse"} and bool(result["text"].strip())
    if answer:
        valid = valid and bool(row["Game"] and result.get("sources"))
    # После неудачного повтора техническая ошибка не является третьей попыткой.
    attempts = invalid + int(not invalid or result.get("reason") != "invalid_format")
    metrics["M03"] = [int(valid), attempts]
    metrics["M07"] = [sum(e.get("status") == "ok" for e in tools), len(tools)]
    return metrics


def report_data(path: Path, *, current_rubric=False):
    path = path.resolve()
    raw = path.read_bytes()
    run = json.loads(raw)
    meta = run["metadata"]
    dataset = dataset_path(meta["split"])
    if meta["dataset_sha256"] != hashlib.sha256(dataset.read_bytes()).hexdigest():
        archived = ROOT / "evaluation" / "runs" / f"{meta['dataset_sha256']}.csv"
        if (
            meta["split"] not in ("visible", "control")
            or not re.fullmatch("[0-9a-f]{64}", meta["dataset_sha256"])
            or not archived.is_file()
            or hashlib.sha256(archived.read_bytes()).hexdigest() != meta["dataset_sha256"]
        ):
            raise ValueError("Версия или выборка eval-сета не совпадает с прогоном")
        dataset = archived
    results = run["results"]
    if not results or not results.keys() <= set(meta["ids"]):
        raise ValueError("Неверный список результатов")
    if meta["split"] == "control" and not results.keys() <= set(CONTROL):
        raise ValueError("Вопрос вне контрольной выборки")
    refs = (
        rows_for("holdout", ids=list(results))
        if meta["split"] == "holdout"
        else visible_rows(dataset, ids=list(results))
    )
    rubric_sha = meta["dataset_sha256"]
    if current_rubric and dataset != dataset_path(meta["split"]):
        current = rows_for(meta["split"], list(results))
        for key, old in refs.items():
            updated = current[key]
            if any(old[k] != updated[k] for k in ("Game", "Query", "Conversation_history")):
                raise ValueError(f"Изменился вопрос {key}, пересчёт невозможен")
            # Для старого ответа судья видит ровно те фото, которые видел агент.
            refs[key] = dict(
                updated,
                Image_paths=old["Image_paths"],
                Context_image_paths=old["Context_image_paths"],
            )
        rubric_sha = hashlib.sha256(dataset_path(meta["split"]).read_bytes()).hexdigest()
    docs = {}
    names = {
        title: key
        for game in CATALOG.values()
        for title, key in game.get("document_aliases", {}).items()
    }
    for file in DATA.glob("*/documents.json"):
        for doc in json.loads(file.read_text()):
            docs[doc["file"]] = doc
            names[doc["title"].replace(". ", ": ") + " — правила"] = doc["id"]
    by_id = {d["id"]: d for d in docs.values()}

    def source(doc, page):
        if not doc or type(page) is not int or not 1 <= page <= doc["pages"]:
            return None
        return {
            "document_id": doc["id"],
            "title": doc["title"],
            "page": page,
            "file": doc["file"],
        }

    def parse_sources(raw_sources, key):
        expected = []
        for pair in raw_sources.strip().strip(";").split(";"):
            if not pair.strip():
                continue
            match = re.fullmatch(r'\("([^"]+)",\s*"([^"]+)"\)', pair.strip())
            if not match:
                raise ValueError(f"Ошибка формата Source для {key}")
            name, pages = match.groups()
            if name.endswith((".jpeg", ".png", ".jpg")):
                continue
            numbers = re.findall(r"\d+", pages.split("PDF")[-1])
            if name not in names or not numbers:
                raise ValueError(f"Неизвестный источник для {key}: {name}")
            for page in numbers:
                item = source(by_id.get(names[name]), int(page))
                if not item:
                    raise ValueError(f"Неверная страница в Source для {key}")
                if item not in expected:
                    expected.append(item)
        return expected

    rows = []
    for key, result in results.items():
        ref = refs[key]
        for field, field_hash in [
            ("Context_image_paths", "context_photo_sha256"),
            ("Image_paths", "photo_sha256"),
        ]:
            if ref[field]:
                photo = photo_path(ref[field])
                pixels = photo.read_bytes()
                if meta.get("input_policy") == INPUT_POLICY:
                    pixels = prepare_photo(pixels)
                if meta.get(field_hash, {}).get(key) != hashlib.sha256(pixels).hexdigest():
                    raise ValueError(f"Фото в {key} изменилось с момента прогона")
        groups = [parse_sources(group, key) for group in re.split(r"\s+ИЛИ\s+", ref["Source"])]
        if len(groups) > 1 and not all(groups):
            raise ValueError(f"Пустой вариант источника для {key}")
        expected = groups[0]
        if "answer" in allowed_actions(ref) and not expected:
            raise ValueError(f"Нет эталонной страницы для {key}")
        result["sources"] = [
            s for c in result["citations"] if (s := source(docs.get(c.get("file")), c.get("page")))
        ]
        rows.append(
            {
                "id": key,
                "ref": ref,
                "result": result,
                "expected": expected,
                "alternatives": groups[1:],
                "photos": [
                    meta.get(field, {}).get(key)
                    for field in ("photo_sha256", "context_photo_sha256")
                ],
                "metrics": automatic(ref, result, expected, alternatives=groups[1:]),
            }
        )
    times = sorted(r["elapsed_ms"] for r in results.values())
    return {
        "run": hashlib.sha256(raw).hexdigest(),
        "name": path.stem,
        "split": meta["split"],
        "input_policy": meta.get("input_policy", "legacy-edition"),
        "dataset_sha256": meta["dataset_sha256"],
        "rubric_sha256": rubric_sha,
        "system": meta.get("system") or meta.get("method", meta.get("model")),
        "rows": rows,
        "total": len(meta["ids"]),
        "p50": times[math.ceil(0.50 * len(times)) - 1],
        "p95": times[math.ceil(0.95 * len(times)) - 1],
        "cost": run["cost_rub"],
        "cost_usd": run.get("cost_usd"),
        "source_policy": "one_complete_group"
        if any(r["alternatives"] for r in rows)
        else "all_pdf_pages",
    }


def write_report(data: dict, output: Path):
    grades = {}
    for row in data["rows"]:
        pending = {key: None for key, value in row["metrics"].items() if value is None}
        if pending:
            grades[row["id"]] = {
                **pending,
                "comment": "",
                "question": row["ref"],
                "response": row["result"]["text"],
                "sources": row["result"]["sources"],
            }
    report = {
        "run": data["run"],
        "review": data.get("review"),
        "grades": grades,
        "rubric_sha256": data.get("rubric_sha256"),
    }
    # Повторный запуск не должен затирать ручную разметку.
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return output


def _read_review(data: dict, path: Path):
    report = json.loads(path.read_text())
    if report.get("version") == 1 and "runs" in report and "holdout" in report:
        # A local review export may contain both systems and the separate draft.
        # Bind votes by the file digest. Never use draft approvals as grades.
        if (
            data["system"] not in ("agent", "rag")
            or data["rubric_sha256"] != data["dataset_sha256"]
        ):
            raise ValueError("Неподходящий прогон или разметка")
        pos = ("agent", "rag").index(data["system"])
        if not isinstance(report["runs"], list) or len(report["runs"]) != 2:
            raise ValueError("Не указаны оба прогона")
        votes = report[data["system"]]
        report = {
            "run": report["runs"][pos],
            "review": {"key": "agent-human-v1"},
            "grades": {},
            "annotations": {
                key: {"score": entry["vote"], "comment": entry.get("comment", "")}
                for key, entry in votes.items()
                if entry.get("vote") is not None
            },
        }
    if report.get("run", report.get("metadata", {}).get("run")) != data["run"]:
        raise ValueError("Оценки относятся к другому прогону")
    rubric = report.get("rubric_sha256", report.get("metadata", {}).get("rubric_sha256"))
    if (
        "metadata" in report
        and not rubric
        and data.get("rubric_sha256") != data.get("dataset_sha256")
    ):
        raise ValueError("Для новых критериев нужен повторный прогон судьи")
    if rubric and rubric != data.get("rubric_sha256"):
        raise ValueError("Оценки получены по другим критериям")
    rows = {r["id"]: r["metrics"] for r in data["rows"]}
    for key, grades in report["grades"].items():
        if key not in rows:
            raise ValueError(f"Нет вопроса {key} в прогоне")
        for metric in ("M01", "M05"):
            value = grades.get(metric)
            if value is not None and (
                rows[key].get(metric, False) is not None
                or type(value) is not int
                or value not in (0, 1)
            ):
                raise ValueError(f"Некорректная оценка {metric} для {key}")
    grades = report["grades"]
    if (report.get("review") or {}).get("key") == "agent-human-v1":
        # В старой форме голос по автоматическому нулю попадал только в annotations.
        for key, vote in report.get("annotations", {}).items():
            score = vote.get("score") if isinstance(vote, dict) else None
            if key not in rows or type(score) is not int or score not in (0, 1):
                raise ValueError(f"Некорректная ручная оценка для {key}")
            metric = "M05" if "M05" in rows[key] else "M01"
            if rows[key].get(metric, False) is None:
                grade = grades.setdefault(key, {})
                if grade.get(metric) not in (None, score):
                    raise ValueError(f"Расходятся ручные оценки для {key}")
                grade[metric] = score
    return report


def read_grades(data: dict, path: Path):
    """Оценки, допустимые по исходным условиям M01 и M05."""
    return _read_review(data, path)["grades"]


def author_scores(data: dict, path: Path):
    """Все решения автора, включая ответы с другим действием. Пропуски не заполняем."""
    report = _read_review(data, path)
    if (report.get("review") or {}).get("key") != "agent-human-v1":
        return {}
    return {key: vote["score"] for key, vote in report.get("annotations", {}).items()}


def author_totals(rows, scores):
    groups = {"Всего": [], "Ответы и уточнения": [], "Из них уточнения": [], "Ожидался отказ": []}
    for row in rows:
        if row["id"] not in scores:
            continue
        score = scores[row["id"]]
        action = row["ref"]["Expected_action"]
        groups["Всего"].append(score)
        groups["Ожидался отказ" if action == "refuse" else "Ответы и уточнения"].append(score)
        if action == "clarify":
            groups["Из них уточнения"].append(score)
    return {name: (sum(group), len(group)) for name, group in groups.items() if group}


def merge_grades(data, ratings=None, judge=None):
    """Human M01 overrides a judge score. M05 always needs a human."""
    merged = {}
    if judge:
        for key, grade in read_grades(data, judge).items():
            if grade.get("M01") is not None:
                merged[key] = {"M01": grade["M01"]}
    if ratings:
        for key, grade in read_grades(data, ratings).items():
            for metric in ("M01", "M05"):
                if grade.get(metric) is not None:
                    merged.setdefault(key, {})[metric] = grade[metric]
    return merged
