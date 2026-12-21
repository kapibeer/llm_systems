import asyncio
import json
import sys
from types import SimpleNamespace

import pytest

from evaluation import judge
from evaluation.calibrate import compare, form
from evaluation.judge import PARTS, evaluate, messages, reference_pages, select
from evaluation.report import report_data, source_score
from evaluation.submission import RUNS
from infrastructure.clients.models import Call


def test_judge_cli_writes_metrics_json(tmp_path, monkeypatch, capsys):
    class Stub:
        def __init__(self, settings):
            assert settings.chat_model == "gpt-5.4"
            assert settings.reasoning_effort == "none"
            assert settings.polza_api_key is None
            self.settings = settings
            self.calls = []

        async def chat(self, messages, tools):
            return {"content": '{"score":1,"reason":"Тест"}'}

        async def close(self):
            pass

    monkeypatch.setattr(judge, "ModelClient", Stub)
    monkeypatch.setattr(judge.Settings, "load", lambda: judge.Settings(openai_api_key="test"))
    run = tmp_path / "baseline.json"
    run.write_bytes((RUNS / run.name).read_bytes())
    argv = ["judge", str(run)]
    monkeypatch.setattr(sys, "argv", argv)
    asyncio.run(judge.main())
    assert "нет оценки для 68 из 80" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == [run]

    argv.append("--execute")
    asyncio.run(judge.main())
    metrics = json.loads((tmp_path / "baseline-judge-balanced-all.json").read_text())["metrics"]
    assert metrics["M01"]["percent"] == 85  # 68 единиц и 12 автоматических нулей
    assert metrics["clarification"]["percent"] == 42.86
    assert metrics["M02"]["total"] == 59 and metrics["M02"]["correct"] == 26
    assert metrics["M02_answered"]["percent"] == 35.05
    assert metrics["M05"]["pending"] == 1 and metrics["M05"]["percent"] is None
    assert metrics["M06"]["total"] == 16 and metrics["M07"]["total"] == 123
    assert "M01: 68/80" in capsys.readouterr().out

    argv.extend(["--ids", "005", "013"])
    asyncio.run(judge.main())
    subset = json.loads((tmp_path / "baseline-judge-balanced-subset.json").read_text())["metrics"]
    assert subset["M01"]["total"] == 2 and subset["M01"]["percent"] == 100
    assert subset["M05"]["total"] == 0 and subset["M05"]["percent"] is None
    assert {file.suffix for file in tmp_path.iterdir()} == {".json"}


def test_sources_require_all_pages_of_the_right_pdfs():
    a, b, c = [{"document_id": doc, "page": n} for doc, n in [("a", 1), ("b", 1), ("a", 2)]]
    assert source_score([a, b], [a, c]) == 0
    assert source_score([a, b], [a, a]) == 0
    assert source_score([a, b], [b, c, a]) == 1
    assert source_score([], []) == 0
    assert source_score([], [a]) == 0


def test_baseline_and_agent_share_the_evaluator():
    baseline = report_data(RUNS / "baseline.json")
    rows = {r["id"]: r for r in baseline["rows"]}
    assert [s["page"] for s in rows["041"]["expected"]] == [7, 9, 14]
    assert len(rows["002"]["expected"]) == 3
    assert rows["011"]["metrics"]["M02"] == 1
    assert rows["013"]["metrics"]["M02"] == 1
    assert rows["030"]["metrics"]["M02"] == 0
    assert rows["008"]["metrics"]["M02"] == 0
    assert len(select(baseline)) == 68
    assert len(select(report_data(RUNS / "agent.json"))) == 71
    with pytest.raises(ValueError):
        select(baseline, ["019"])
    with pytest.raises(ValueError):
        select(baseline, ["003"])
    parts = messages(rows["014"], reference_pages())[-1]["content"]
    assert sum(p["type"] == "image_url" for p in parts) == 2
    body = json.loads(parts[-1]["text"])
    assert "candidate" in body and body["rules"]
    assert not set(body) & {"Notes", "citations", "metrics", "grades", "Source"}


def test_judge_validates_and_reuses_results(tmp_path):
    class Stub:
        settings = SimpleNamespace(chat_model="fake")

        def __init__(self):
            self.calls = []

        async def chat(self, messages, tools):
            self.calls.append(Call("chat", 11, "ok", cost_rub=0.1))
            return {
                "content": json.dumps(
                    {"score": 0 if len(self.calls) == 1 else True, "reason": "Тест"}
                )
            }

    data = report_data(RUNS / "baseline.json")
    rows = select(data, ["005", "013"])
    stub = Stub()
    output = tmp_path / "test.json"
    pages = reference_pages()
    for _ in range(2):
        result = asyncio.run(evaluate(stub, data, rows, pages, output))
        assert list(result["grades"]) == ["005"]
        assert result["errors"] == {"013": "invalid_verdict"}
    assert len(stub.calls) == 3
    assert result["cost_rub"] == 0.3


def test_human_validation_is_separate(tmp_path):
    data = report_data(RUNS / "baseline.json")
    assert set(PARTS["check"]).isdisjoint(PARTS["tune"])
    assert len(select(data, PARTS["check"])) == 20 and len(select(data, PARTS["tune"])) == 30
    path = form(data, tmp_path / "baseline.json")
    assert path.name == "baseline-calibration-ratings.json"
    human = json.loads(path.read_text())
    assert len(human["grades"]) == 50
    assert all(grade["M01"] is None for grade in human["grades"].values())
    for key in PARTS["check"]:
        human["grades"][key]["M01"] = 0
    judge = {"metadata": {"run": data["run"]}, "grades": {k: {"M01": 0} for k in PARTS["check"]}}
    judge["grades"][PARTS["check"][0]] = {"M01": 1}
    score = compare(data, human, judge, "check")
    assert score["agreement"] == score["error_recall"] == 0.95
    with pytest.raises(ValueError, match="ручной калибровки"):
        compare(data, judge, judge, "check")
    del judge["grades"][PARTS["check"][0]]
    with pytest.raises(ValueError, match="Нет пары"):
        compare(data, human, judge, "check")
