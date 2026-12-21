"""Integration tests with real retrieval and synthetic model replies, never scored as a run."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from app.bootstrap import create_app
from domain.catalog import EDITIONS, GAMES, expansions, family_for, parse_scope, resolve_edition
from domain.entities.dialog import Question
from domain.entities.search import Scope
from evaluation.dashboard import stats, summary
from evaluation.dataset import load_agent
from evaluation.replay import replay
from evaluation.runner import run_cases
from infrastructure.telemetry import Log
from usecases.agent import PROMPT, messages_for


class MockModel:
    settings = SimpleNamespace(chat_model="mock", embedding_model="mock", reasoning_effort="low")

    def __init__(self):
        self.calls = []

    async def chat(self, messages, tools):
        last = messages[-1]
        if last["role"] == "tool":
            docs = json.loads(last["content"])["documents"]
            rules = docs[0]["sections"][0]["rules"] if docs else []
            if not rules:
                return {"content": '{"action":"refuse","text":"Нет правила."}'}
            return {
                "content": json.dumps(
                    {"action": "answer", "text": "Тест", "citation_ids": [rules[0]["citation_id"]]}
                ),
                "reasoning": "unneeded-data",
            }
        context = json.loads(messages[1]["content"][-1]["text"])
        assert "task" not in context
        if not tools:
            assert "supported_editions" in context
            return {"content": '{"action":"clarify","text":"Какая игра?"}'}
        return {
            "tool_calls": [
                {
                    "id": "abc",
                    "type": "function",
                    "function": {
                        "name": "search_rules",
                        "arguments": '{"query":"карта игрок ход"}',
                    },
                }
            ]
        }


def test_common_system_prompt_for_every_game_with_or_without_photo():
    photo = b"\xff\xd8\xff"
    for edition, (family, _) in EDITIONS.items():
        for image in (None, photo):
            question = Question("Что это?", Scope(edition=edition), photo=image)
            system, user = messages_for(question)
            assert system == {"role": "system", "content": PROMPT}
            context = json.loads(user["content"][-1]["text"])
            assert "task" not in context and context["game"] == GAMES[family]
            assert "component_prefix" not in context
    system, user = messages_for(Question("Что это?", None))
    assert system == {"role": "system", "content": PROMPT}
    assert "supported_editions" in json.loads(user["content"][-1]["text"])
    assert "task=" not in PROMPT and not any(title in PROMPT for title in GAMES.values())


def test_edition_matching_uses_the_selected_game_only():
    for version, text, expected in [
        ("ticket_to_ride", "Играем в Европу", "ttr_europe"),
        ("adventure_road", "У нас Истоки", "adventure_road_origins"),
        ("dune", "Что даёт обычная карта?", "dune"),
        ("dune", "Играем в Восстание", "uprising"),
        ("dune", "Что за карта из Европы?", "dune"),
        ("ticket_to_ride", "Европа или США?", "ticket_to_ride"),
    ]:
        assert resolve_edition(Scope(edition=version), text).edition == expected


def test_agent_traces_require_explicit_selection(monkeypatch, capsys):
    from app.main import parse_args

    monkeypatch.setattr("sys.argv", ["app.main", "traces"])
    with pytest.raises(SystemExit) as exc:
        parse_args()
    assert exc.value.code == 2 and "--ids" in capsys.readouterr().err
    monkeypatch.setattr("sys.argv", ["app.main", "traces", "--ids", "003"])
    assert parse_args().ids == ["003"]


def test_full_eval_routes_and_replays(tmp_path):
    async def check():
        cases = load_agent()
        async with create_app() as app:
            app.client = MockModel()
            assert len(cases) == 100
            path = await run_cases(app.agent(), app, cases, tmp_path)
            assert "data:image" not in path.read_text() and "unneeded-data" not in path.read_text()
            info = json.loads(path.read_text())
            assert set(info["results"]) == set(cases)
            assert "review_model" not in info["metadata"]
            assert info["metadata"]["agent_version"] == 16
            assert info["metadata"]["photo_guidance"]
            assert info["metadata"]["reasoning_effort"] == "low"
            assert info["metadata"]["temperature"] is None
            assert info["metadata"]["reference_limit"] == 3
            for key, result in info["results"].items():
                assert result["action"] != "error"
                assert all(t["phase"] == "agent" for t in result["trace"] if t["type"] == "model")
                if not cases[key].scope:
                    continue
                family = family_for(cases[key].scope.edition)
                docs = {d.file for d in app.games[family].documents.values()}
                assert all(c["file"] in docs for c in result["citations"])
                record = result["telemetry"]
                root = next(s for s in record["spans"] if s["name"] == "question")
                assert not root["parent"]
                assert all(s["parent"] == root["id"] for s in record["spans"] if s is not root)
                assert [e for e in result["trace"] if e.get("output") is not None]
        assert summary(path)["n"] == 100
        assert await replay(path) == 100
        info["results"]["002"]["trace"][0]["input_hash"] = "changed"
        path.write_text(json.dumps(info))
        with pytest.raises(ValueError, match="Изменился вход"):
            await replay(path, ["002"])
        info["metadata"]["agent_version"] = 8
        path.write_text(json.dumps(info))
        with pytest.raises(ValueError, match="версию агента"):
            await replay(path, ["002"])

    asyncio.run(check())


def test_editions_and_isolation():
    async def check():
        async with create_app() as app:
            assert set(app.games) == set(GAMES)
            for edition, (family, title) in EDITIONS.items():
                db = app.games[family]
                assert parse_scope(GAMES[family], title).edition == edition
                base = Scope(edition=edition, expansions=())
                assert db.allowed(base)
                assert not any(
                    db.chunks[k].document_id in expansions(edition) for k in db.allowed(base)
                )
                for addon in expansions(edition):
                    scope = Scope(edition=edition, expansions=(addon,))
                    assert any(db.chunks[k].document_id == addon for k in db.allowed(scope))
            assert parse_scope("Иниш", "Иниш: Немед").expansions == ("inis_nemed",)
            assert parse_scope("Дюна: Империя", "Кровные узы").only_addon == "bloodlines"
            with pytest.raises(ValueError):
                Scope(edition="inis", expansions=("immortality",))
            for db in app.games.values():
                for c in db.chunks.values():
                    assert 1 <= c.page <= db.documents[c.document_id].pages
                for s in db.symbols:
                    assert s.source_ids and set(s.source_ids) <= db.chunks.keys()

    asyncio.run(check())


def test_invalid_tool_reply_and_unsafe_photo_text():
    async def check():
        class Invalid:
            async def chat(self, messages, tools):
                if any(p["type"] == "image_url" for p in messages[1]["content"]):
                    return {"content": '{"action":"clarify","text":"https://bad.invalid"}'}
                return {"tool_calls": 7}

        async with create_app() as app:
            app.client = Invalid()
            agent = app.agent()
            for q in (Question("Что?", Scope(edition="inis")), load_agent(["002"])["002"]):
                result = await agent.ask(q)
                assert result.reason == "invalid_format" and "https" not in result.text
                assert len(result.trace) == 2

    asyncio.run(check())


def test_log_expiry_and_dashboard(tmp_path):
    old = tmp_path / "2000-01-01.jsonl"
    old.write_text("test")
    log = Log(tmp_path)
    assert not old.exists()
    log.write({"channel": "health", "ok": True})
    counts = stats(
        [
            {
                "channel": "telegram",
                "action": "answer",
                "steps": 2,
                "elapsed_ms": 100,
                "photo": True,
                "cost_rub": None,
            },
            {
                "channel": "telegram",
                "action": "error",
                "steps": 3,
                "elapsed_ms": 30000,
                "photo": False,
                "cost_rub": 1,
            },
            {"channel": "health", "timestamp": "2026-01-01T00:00:00Z", "ok": True},
            {"channel": "health", "timestamp": "2026-01-01T00:02:00Z", "ok": True},
        ]
    )
    assert counts["health_pct"] == 66.67
    assert counts["rub_total"] is None
    assert counts["error_pct"] == 50 and counts["e2e_p95_ms"] == 30000


def test_control_is_a_fixed_slice_of_the_original_set(tmp_path):
    from collections import Counter

    from evaluation.dataset import CANARY, CONTROL, load_baseline, rows_for
    from evaluation.judge import PARTS
    from evaluation.report import report_data
    from infrastructure.config.settings import DATA
    from usecases.baseline import Baseline

    rows = rows_for("control")
    assert len(rows) == 20 and set(rows) == set(CONTROL) < rows_for().keys()
    assert not set(CONTROL).intersection(CANARY)
    assert not set(CONTROL).intersection(PARTS["check"] + PARTS["tune"])
    assert sorted(Counter(r["Game"] for r in rows.values()).values()) == [5] * 4
    assert Counter(r["Expected_action"] for r in rows.values()) == {
        "answer": 12,
        "clarify": 4,
        "refuse": 4,
    }
    assert sum(bool(r["Image_paths"] or r["Context_image_paths"]) for r in rows.values()) == 5
    with pytest.raises(ValueError, match="вне контрольной"):
        load_agent(ids=["002"], split="control")
    cases = load_baseline(ids=["025"], split="control")
    assert cases == load_agent(ids=["025"])
    saved = asyncio.run(run_cases(Baseline(DATA, None), None, cases, tmp_path, split="control"))
    assert report_data(saved)["split"] == "control"
    assert asyncio.run(replay(saved)) == 1


def test_comparison_canary_and_ratings(tmp_path):
    from evaluation.compare import compare
    from evaluation.dataset import CANARY, visible_rows
    from evaluation.report import merge_grades, report_data
    from evaluation.submission import RUNS

    baseline = RUNS / "baseline.json"
    assert len(set(CANARY)) == 20
    assert {row["Expected_action"] for row in visible_rows(ids=CANARY).values()} == {
        "answer",
        "clarify",
        "refuse",
    }
    with pytest.raises(ValueError, match="одни и те же"):
        compare([baseline], [RUNS / "control_2/agent.json"])
    with pytest.raises(ValueError, match="несколько раз"):
        compare([baseline], [baseline])
    altered = json.loads(baseline.read_text())
    altered["metadata"]["model"] = "test"
    altered["results"]["003"]["action"] = "clarify"
    path = tmp_path / "test.json"
    path.write_text(json.dumps(altered))
    result = compare([baseline], [path], canary=True)
    assert result["delta"]["M04"] == 5 and result["canary_pass"] is None
    data = report_data(baseline)
    judge = tmp_path / "judge.json"
    judge.write_text(json.dumps({"metadata": {"run": data["run"]}, "grades": {"013": {"M01": 1}}}))
    ratings = tmp_path / "human.json"
    ratings.write_text(
        json.dumps({"run": data["run"], "grades": {"013": {"M01": 0}, "019": {"M05": 1}}})
    )
    assert merge_grades(data, None, judge) == {"013": {"M01": 1}}
    assert merge_grades(data, ratings, judge) == {"013": {"M01": 0}, "019": {"M05": 1}}
