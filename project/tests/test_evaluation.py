import asyncio
import json

import pytest

from evaluation.dataset import load_baseline, visible_rows
from evaluation.report import automatic, read_grades, report_data, write_report
from evaluation.runner import run_cases
from infrastructure.config.settings import DATA
from usecases.baseline import Baseline


def test_baseline_reads_both_photos_and_limits_the_edition(monkeypatch):
    example = load_baseline(["014"])["014"]
    photos = []

    def ocr(photo):
        photos.append(photo)
        return f"фото{len(photos)}"

    system = Baseline(DATA.parent, ocr)

    def search(query, allowed, limit):
        assert query == f"{example.history} {example.text} фото1 фото2".strip()
        assert {system.chunks[key]["document_id"] for key in allowed} == {"ttr_europe"}
        assert limit == 1
        return [min(allowed)]

    monkeypatch.setattr(system.index, "search", search)
    result = asyncio.run(system.ask(example))
    assert photos == [example.context_photo, example.photo]
    assert len(result.citations) == 1 and result.action == "answer"


def test_action_is_not_a_manual_grade():
    row = visible_rows(ids=["003"])["003"]
    result = {"action": "clarify", "text": "Какая ячейка?", "trace": [], "component_ids": []}
    metrics = automatic(row, result)
    assert metrics["M04"] == 1 and metrics["M01"] is None
    assert "M02" not in metrics and "M05" not in metrics
    metrics = automatic(
        row, dict(result, action="answer", sources=[{"document_id": "inis", "page": 1}])
    )
    assert metrics["M04"] == metrics["M01"] == metrics["M02"] == 0
    metrics = automatic(dict(row, Expected_action="refuse"), result)
    assert metrics["M05"] == 0 and "M01" not in metrics


def test_m06_and_failed_attempts():
    row = visible_rows(ids=["002"])["002"]
    result = {
        "action": "answer",
        "text": "Ответ",
        "component_ids": [],
        "sources": [{"document_id": "inis", "page": 1}],
        "trace": [
            {"type": "model", "status": "invalid_format"},
            {"type": "tool", "status": "TimeoutError"},
            {"type": "tool", "status": "ok"},
        ],
    }
    metrics = automatic(row, result)
    assert metrics["M06"] == 0
    assert metrics["M03"] == metrics["M07"] == [1, 2]
    result["component_ids"] = json.loads(row["Expected_component_ids"])
    assert automatic(row, result)["M06"] == 1
    with pytest.raises(ValueError, match="M06"):
        automatic(dict(row, Expected_component_ids="[]"), result)
    assert "M06" not in automatic(dict(row, M06_applicable="false"), result)


def test_saved_run_and_dataset_version(tmp_path):
    system = Baseline(DATA.parent, None)
    file = asyncio.run(run_cases(system, None, load_baseline(["053"]), tmp_path))
    assert list(tmp_path.iterdir()) == [file]
    run = json.loads(file.read_text())
    assert run["cost_rub"] == 0 and run["elapsed_ms"] >= 0
    assert run["metadata"]["ids"] == ["053"]
    assert run["results"]["053"]["action"] == "answer"
    data = report_data(file)
    path = write_report(data, tmp_path / "ratings.json")
    grades = read_grades(data, path)
    assert grades["053"]["M01"] is None
    assert "Expected_response" in grades["053"]["question"]
    assert grades["053"]["response"] == run["results"]["053"]["text"]
    with pytest.raises(FileExistsError):
        write_report(data, path)
    run["metadata"]["dataset_sha256"] = "changed"
    file.write_text(json.dumps(run))
    with pytest.raises(ValueError, match="Версия"):
        report_data(file)
