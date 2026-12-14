"""Проверка сохранённого прогона и подготовка данных для ручной оценки."""

import hashlib
import json
import math
import re
from pathlib import Path

from evaluation.dataset import DATASET, photo_path, visible_rows
from infrastructure.config.settings import DATA

DUNE_TITLES = {
    "Дюна: Империя — правила": "imperium",
    "Дюна: Империя — справочник ячеек": "imperium_reference",
    "Дюна: Империя. Восстание — правила": "uprising",
    "Дюна: Империя. Восстание — справочник ячеек": "uprising_reference",
    "Дюна: Империя — Кровные узы": "bloodlines",
    "Дюна: Империя — Расцвет иксианцев": "rise_of_ix",
}


def source_score(expected, cited):
    """M02. Нужны все эталонные страницы именно соответствующих PDF."""
    required = {(s["document_id"], s["page"]) for s in expected}
    actual = {(s["document_id"], s["page"]) for s in cited}
    return int(bool(required) and required <= actual)


def automatic(row, result, expected=()):
    action = result["action"]
    target = row["Expected_action"]
    answer = action == "answer"
    matches = action == target
    metrics = {"M04": int(matches)}
    if target == "refuse":
        metrics["M05"] = None if matches else 0
    else:
        metrics["M01"] = None if matches else 0
    if answer:
        metrics["M02"] = source_score(expected, result.get("sources", []))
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
        valid = valid and bool(row["Game"] and row["Edition"] and result.get("sources"))
    # После неудачного повтора техническая ошибка не является третьей попыткой.
    attempts = invalid + int(not invalid or result.get("reason") != "invalid_format")
    metrics["M03"] = [int(valid), attempts]
    metrics["M07"] = [sum(e.get("status") == "ok" for e in tools), len(tools)]
    return metrics


def report_data(path: Path):
    path = path.resolve()
    raw = path.read_bytes()
    run = json.loads(raw)
    meta = run["metadata"]
    if (
        meta["split"] != "visible"
        or meta["dataset_sha256"] != hashlib.sha256(DATASET.read_bytes()).hexdigest()
    ):
        raise ValueError("Версия или выборка eval-сета не совпадает с прогоном")
    results = run["results"]
    if not results or not results.keys() <= set(meta["ids"]):
        raise ValueError("Неверный список результатов")
    refs = visible_rows(ids=list(results))
    docs = {}
    names = DUNE_TITLES.copy()
    for file in DATA.parent.glob("*/documents.json"):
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

    rows = []
    for key, result in results.items():
        ref = refs[key]
        for field, field_hash in [
            ("Context_image_paths", "context_photo_sha256"),
            ("Image_paths", "photo_sha256"),
        ]:
            if ref[field]:
                photo = photo_path(ref[field])
                if (
                    meta.get(field_hash, {}).get(key)
                    != hashlib.sha256(photo.read_bytes()).hexdigest()
                ):
                    raise ValueError(f"Фото в {key} изменилось с момента прогона")
        expected = []
        for pair in ref["Source"].strip().strip(";").split(";"):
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
        if ref["Expected_action"] == "answer" and not expected:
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
                "metrics": automatic(ref, result, expected),
            }
        )
    times = sorted(r["elapsed_ms"] for r in results.values())
    return {
        "run": hashlib.sha256(raw).hexdigest(),
        "name": path.stem,
        "system": meta.get("method", meta.get("model")),
        "rows": rows,
        "total": len(meta["ids"]),
        "p50": times[math.ceil(0.50 * len(times)) - 1],
        "p95": times[math.ceil(0.95 * len(times)) - 1],
        "cost": run["cost_rub"],
        "source_policy": "all_pdf_pages",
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
    report = {"run": data["run"], "review": data.get("review"), "grades": grades}
    # Повторный запуск не должен затирать ручную разметку.
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return output


def read_grades(data: dict, path: Path):
    report = json.loads(path.read_text())
    if report.get("run") != data["run"]:
        raise ValueError("Оценки относятся к другому прогону")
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
    return report["grades"]
