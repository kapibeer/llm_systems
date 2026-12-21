import asyncio
import json

import pytest

from evaluation.dataset import load_baseline, question, visible_rows
from evaluation.report import automatic, read_grades, report_data, write_report
from evaluation.runner import run_cases
from evaluation.submission import RUNS
from infrastructure.config.settings import DATA
from usecases.baseline import Baseline


def test_edition_annotation_is_hidden():
    for row in visible_rows().values():
        assert question(row) == question(dict(row, Edition="Другая редакция"))


def test_baseline_reads_both_photos_and_limits_the_edition(monkeypatch):
    example = load_baseline(["014"])["014"]
    photos = []

    def ocr(photo):
        photos.append(photo)
        return f"фото{len(photos)}"

    system = Baseline(DATA, ocr)
    named = load_baseline(["083"])["083"]
    allowed = system.allowed("ticket_to_ride", named.edition, named.scope)
    assert {system.chunks[key]["document_id"] for key in allowed} == {"ttr_europe"}

    def search(query, allowed, limit):
        assert query == f"{example.history} {example.text} фото1 фото2".strip()
        assert {system.chunks[key]["document_id"] for key in allowed} == {
            "ttr_europe",
            "ttr_usa",
            "ttr_amsterdam",
            "ttr_netherlands",
        }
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
    assert metrics["M04"] == metrics["M01"] == metrics["M02_answered"] == 0
    assert "M02" not in metrics
    metrics = automatic(dict(row, Expected_action="refuse", Allowed_actions='["refuse"]'), result)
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
    system = Baseline(DATA, None)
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


def test_allowed_alternatives_are_explicit_and_never_relax_refusals():
    from evaluation.dataset import allowed_actions

    rows = visible_rows()
    flexible = {k for k, r in rows.items() if len(allowed_actions(r)) > 1}
    assert flexible == {"007", "023", "034", "058", "069", "070", "075", "082", "097"}
    for k in flexible:
        row = rows[k]
        assert row["Answer_criteria"] and row["Clarification_criteria"]
        for a in ("answer", "clarify", "refuse", "error"):
            metrics = automatic(row, {"action": a, "text": "Текст", "trace": []})
            assert metrics["M04"] == int(a in ("answer", "clarify"))
            assert metrics["M01"] == (None if metrics["M04"] else 0)
    for k in ("003", "057", "068", "096", "098", "099"):
        assert allowed_actions(rows[k]) == ["clarify"]
    with pytest.raises(ValueError):
        allowed_actions(dict(rows["023"], Answer_criteria=""))
    with pytest.raises(ValueError):
        allowed_actions(dict(rows["023"], Expected_action="refuse"))


def test_source_coverage_depends_on_the_reference_action():
    from evaluation.judge import summarize

    refs = visible_rows()
    page = [{"document_id": "bloodlines", "page": 4}]
    for action in ("answer", "refuse", "clarify", "error"):
        result = {"action": action, "sources": page, "text": "Текст", "trace": []}
        required = automatic(refs["001"], result, page)
        assert required["M02"] == int(action == "answer")
        for key in ("007", "040", "087"):
            metrics = automatic(refs[key], result, page)
            assert "M02" not in metrics
            assert ("M02_answered" in metrics) == (action == "answer")

    for path in (RUNS / "baseline.json", RUNS.parent / "improvement/rag.json"):
        rows = report_data(path, current_rubric=True)["rows"]
        metrics = summarize(rows, {})
        assert metrics["M02"]["total"] == 59
        assert metrics["M02_answered"]["total"] == sum(
            r["result"]["action"] == "answer" for r in rows
        )


def test_source_alternatives_must_not_mix_pages():
    def page(doc, n):
        return {"document_id": doc, "page": n}

    first = [page("a", 1), page("a", 2)]
    second = [page("b", 1), page("b", 2)]
    row = visible_rows()["007"]

    def score(pages):
        result = {"action": "answer", "sources": pages, "text": "Текст", "trace": []}
        return automatic(row, result, first, alternatives=[second])["M02_answered"]

    assert score(first) == score(second) == 1
    assert score([first[0], second[1]]) == score([first[0]]) == score([]) == 0


def test_current_source_groups_are_complete_and_have_unique_judge_pages():
    from evaluation.judge import reference_facts, reference_pages

    pages = reference_pages()
    rows = report_data(RUNS / "baseline.json", current_rubric=True)["rows"]
    assert len(rows) == 100
    for row in rows:
        groups = [row["expected"], *row["alternatives"]]
        keys = [{(p["document_id"], p["page"]) for p in group} for group in groups]
        for i, group in enumerate(keys):
            assert all(pages[key].strip() for key in group), row["id"]
            assert not any(other <= group for j, other in enumerate(keys) if i != j), row["id"]
        assert len(reference_facts(row, pages)["rules"]) == len(set.union(*keys))


def test_current_rubric_accepts_equivalent_pages_but_requires_the_exception():
    data = report_data(RUNS / "baseline.json", current_rubric=True)
    rows = {r["id"]: r for r in data["rows"]}

    def score(key, *sources):
        row = rows[key]
        result = dict(
            row["result"],
            action="answer",
            sources=[{"document_id": doc, "page": page} for doc, page in sources],
        )
        metrics = automatic(row["ref"], result, row["expected"], alternatives=row["alternatives"])
        return metrics["M02_answered"]

    for page in (11, 20):
        assert score("021", ("uprising", page), ("bloodlines", 5)) == 1
        assert score("021", ("uprising", page), ("bloodlines", 12)) == 0
    assert score("021", ("bloodlines", 5)) == 0
    assert score("042", ("adventure_road", 15)) == 1
    assert score("042", ("adventure_road_origins", 9)) == 1
    assert score("042", ("adventure_road_origins", 22)) == 0
    for base in (("ttr_europe", 3), ("ttr_usa", 2)):
        assert score("075", base, ("ttr_netherlands", 2), ("ttr_netherlands", 3)) == 1
        assert score("075", base, ("ttr_netherlands", 2)) == 0
    assert score("012") == 0


def test_archived_control_uses_its_own_rubric_and_accepts_explicit_rescoring(tmp_path):
    path = RUNS.parent / "improvement/control_2/rag.json"
    original = report_data(path)
    updated = report_data(path, current_rubric=True)
    assert original["dataset_sha256"] == original["rubric_sha256"] != updated["rubric_sha256"]
    before = {r["id"]: r for r in original["rows"]}
    after = {r["id"]: r for r in updated["rows"]}
    assert [s["page"] for s in before["062"]["expected"]] == [4, 6]
    for key, pages in (("051", [9, 11]), ("062", [4, 5, 6, 11])):
        row = after[key]
        groups = [row["expected"], *row["alternatives"]]
        assert [[s["page"] for s in group] for group in groups] == [[p] for p in pages]

    sample = json.loads(path.read_text())
    sample["metadata"]["ids"].append("001")
    sample["results"]["001"] = sample["results"].pop("051")
    invalid = tmp_path / "outside-control.json"
    invalid.write_text(json.dumps(sample))
    with pytest.raises(ValueError, match="вне контрольной выборки"):
        report_data(invalid)


def test_new_rubric_keeps_original_photo_and_reuses_human_votes(tmp_path, monkeypatch):
    import csv
    import hashlib

    from evaluation import report
    from evaluation.calibrate import agent_agreement
    from evaluation.judge import messages, reference_pages

    # Имитируем смену снимка и критериев на временной копии данных.
    baseline = RUNS / "baseline.json"
    refs = {r["id"]: r for r in report_data(baseline)["rows"]}
    original = visible_rows(ids=["003", "006", "023"])
    original["003"]["Image_paths"] = refs["002"]["ref"]["Image_paths"]
    original["023"]["Allowed_actions"] = '["clarify"]'
    archive = tmp_path / "evaluation/runs"
    archive.mkdir(parents=True)
    csv_path = archive / "sample.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=original["003"].keys())
        writer.writeheader()
        writer.writerows(original.values())
    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    csv_path.rename(archive / f"{digest}.csv")
    monkeypatch.setattr(report, "ROOT", tmp_path)
    sample = json.loads(baseline.read_text())
    meta = sample["metadata"]
    meta["ids"] = list(original)
    meta["dataset_sha256"] = digest
    meta["photo_sha256"] = {"003": meta["photo_sha256"]["002"]}
    meta["context_photo_sha256"] = {}
    sample["results"] = {k: sample["results"][k] for k in original}
    for k, citations in (("006", refs["006"]["alternatives"][0]), ("023", refs["023"]["expected"])):
        sample["results"][k].update(action="answer", text="Объяснение", citations=citations)
    run = tmp_path / "sample.json"
    run.write_text(json.dumps(sample))
    old = report_data(run)
    new = report_data(run, current_rubric=True)
    by_id = {r["id"]: r for r in new["rows"]}
    assert old["run"] == new["run"] and new["rubric_sha256"] != old["rubric_sha256"]
    assert by_id["003"]["ref"]["Image_paths"] != visible_rows()["003"]["Image_paths"]
    assert by_id["006"]["metrics"]["M02"] == 1
    assert by_id["023"]["metrics"]["M01"] is None
    assert by_id["023"]["metrics"]["M02_answered"] == 1
    assert "M02" not in by_id["023"]["metrics"]
    info = json.loads(messages(by_id["023"], reference_pages())[-1]["content"][-1]["text"])
    assert info["candidate_action"] == "answer"
    assert info["Expected_response"] == info["Answer_criteria"]
    assert "Clarification_criteria" not in info
    human = tmp_path / "ratings.json"
    judge = tmp_path / "judge.json"
    human.write_text(
        json.dumps(
            {
                "run": old["run"],
                "review": {"key": "agent-human-v1"},
                "annotations": {"023": {"score": 1}, "003": {"score": 1}},
                "grades": {},
            }
        )
    )
    judge.write_text(
        json.dumps(
            {
                "metadata": {"run": old["run"], "rubric_sha256": new["rubric_sha256"]},
                "grades": {"023": {"M01": 1}},
            }
        )
    )
    assert read_grades(new, human) == {"023": {"M01": 1}}
    assert not read_grades(old, human)
    assert agent_agreement(new, human, judge)["matches"] == 1
    with pytest.raises(ValueError, match="критериям"):
        read_grades(old, judge)
    judge.write_text(json.dumps({"metadata": {"run": old["run"]}, "grades": {}}))
    with pytest.raises(ValueError, match="повторный прогон"):
        read_grades(new, judge)


def test_comparison_excludes_changed_photos_and_checks_judge(monkeypatch):
    from evaluation import compare

    def series(name, judge):
        data = {
            "system": "agent",
            "run": name,
            "judge": judge,
            "split": "visible",
            "input_policy": "game",
            "rubric_sha256": "same",
        }
        rows = {
            k: {
                "photos": [photo, None],
                "id": k,
                "metrics": {"M04": 1},
                "ref": {"Expected_action": "answer"},
                "result": {"elapsed_ms": 1, "cost_rub": 0, "action": "answer", "text": "Да"},
            }
            for k, photo in [("001", None), ("002", name)]
        }
        return [(data, rows, {})]

    monkeypatch.setattr(compare, "runs", lambda args, *a, **kw: series(*args))
    result = compare.compare(("a", "v1"), ("b", "v1"), current_rubric=True)
    assert result["n"] == 1 and result["excluded_changed_photos"] == ["002"]
    with pytest.raises(ValueError, match="судьи"):
        compare.compare(("a", "v1"), ("b", "v2"), current_rubric=True)
    with pytest.raises(ValueError, match="фото"):
        compare.compare(("a", "v1"), ("b", "v1"))


def test_author_can_accept_a_different_action_without_changing_strict_scores(tmp_path):
    from evaluation.report import author_scores, author_totals

    rows = [
        {"id": "a", "ref": {"Expected_action": "answer"}, "metrics": {"M01": 0}},
        {"id": "b", "ref": {"Expected_action": "refuse"}, "metrics": {"M05": None}},
        {"id": "c", "ref": {"Expected_action": "clarify"}, "metrics": {"M01": None}},
    ]
    data = {"rows": rows, "run": "run", "rubric_sha256": "rubric"}
    review = {
        "run": "run",
        "rubric_sha256": "rubric",
        "review": {"key": "agent-human-v1"},
        "grades": {},
        "annotations": {"a": {"score": 1}, "b": {"score": 0}},
    }
    path = tmp_path / "ratings.json"
    path.write_text(json.dumps(review))
    votes = author_scores(data, path)
    assert votes == {"a": 1, "b": 0}
    assert author_totals(rows, votes)["Всего"] == (1, 2)
    assert read_grades(data, path) == {"b": {"M05": 0}}
    assert rows[0]["metrics"]["M01"] == 0
    for changes in (
        {"run": "x"},
        {"rubric_sha256": "x"},
        {"grades": {"b": {"M05": 1}}},
        {"annotations": {"a": {"score": True}}},
        {"annotations": {"d": {"score": 0}}},
    ):
        path.write_text(json.dumps(review | changes))
        with pytest.raises(ValueError):
            author_scores(data, path)


def test_submission_keeps_each_vote_and_only_real_judge_scores():
    import csv

    from evaluation.report import author_scores
    from evaluation.submission import scores_csv

    data = report_data(RUNS / "agent.json")
    votes = author_scores(data, RUNS / "agent-ratings.json")
    judge = read_grades(data, RUNS / "agent-judge-all.json")
    output = scores_csv(data["rows"], votes, judge)
    assert output == (RUNS / "scores.csv").read_text()
    table = list(csv.DictReader(output.splitlines()))
    assert len(table) == len(votes) == 100
    assert {r["id"]: int(r["score"]) for r in table} == votes
    assert {r["id"] for r in table if r["judge_M01"]} == judge.keys()
    votes.pop(table[0]["id"])
    with pytest.raises(ValueError, match="оценка автора"):
        scores_csv(data["rows"], votes, judge)
