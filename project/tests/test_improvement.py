import asyncio
import json

import httpx
import pytest

from domain.entities.dialog import CatalogExamples, Question
from domain.entities.errors import ProviderError
from evaluation import dataset
from evaluation.dashboard import events, summary
from evaluation.judge import GROUND, PROMPT, V2, judge_inputs, messages
from evaluation.replay import replay
from evaluation.report import report_data
from evaluation.submission import RUNS, check_files
from infrastructure.clients.context import CONTEXT_LIMIT, IMAGE_RESERVE, check_context, estimate
from infrastructure.clients.models import ModelClient, _response_input
from infrastructure.config.settings import Settings
from infrastructure.telemetry import request
from usecases.agent import Agent
from usecases.rag import HybridRag


@pytest.mark.parametrize("kind", ["messages", "input"])
def test_context_counts_photos_tools_output_and_history(kind):
    body = {
        kind: [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_image" if kind == "input" else "image_url",
                        "image_url": "image",
                    }
                ],
            }
        ],
        "tools": [{"description": "правила"}],
        "max_output_tokens": 2400,
    }
    cost = estimate(body)
    assert cost["images"] == 1 and cost["budget_used"] > IMAGE_RESERVE + 2400
    check_context(body)
    body[kind].append({"type": "function_call_output", "output": "а" * 110_000})
    with pytest.raises(ProviderError, match="context_limit"):
        check_context(body)
    body[kind].pop()
    body["tools"][0]["description"] = "x" * CONTEXT_LIMIT
    with pytest.raises(ProviderError):
        check_context(body)


@pytest.mark.parametrize("kind", ["messages", "input"])
@pytest.mark.parametrize("keep", [0, 1, 2])
def test_only_catalog_examples_can_be_removed(kind, keep):
    def image(name):
        return {"type": "image_url", "image_url": {"url": name}}

    def text(name):
        return {"type": "text", "text": name}

    history = [
        {"role": "user", "content": [text("a"), image("first"), text("b"), image("second")]},
        {"role": "tool", "content": "rule", "tool_call_id": "read"},
        {
            "role": "user",
            "content": CatalogExamples(
                [text("refs"), text("A"), image("a"), text("B"), image("b")]
            ),
        },
    ]
    body = {kind: history if kind == "messages" else _response_input(history, {})}
    original = json.dumps(history)
    body["padding"] = "x" * (CONTEXT_LIMIT - (keep + 2) * IMAGE_RESERVE - 6000)
    with request("eval") as record:
        check_context(body)
    assert json.dumps(history) == original
    assert estimate(body)["images"] == keep + 2
    assert "first" in json.dumps(body) and "second" in json.dumps(body)
    assert "rule" in json.dumps(body)
    assert len(body[kind]) == (3 if keep else 2)
    check = next(s for s in record["spans"] if s["name"] == "context.check")
    assert list(check.get("omitted_reference_ids", ())) == ["B", "A"][: 2 - keep]
    body["padding"] = "x" * CONTEXT_LIMIT
    with pytest.raises(ProviderError, match="context_limit"):
        check_context(body)
    assert estimate(body)["images"] == 2


def test_overflow_local_and_remote_no_retry():
    async def scenario():
        client = ModelClient(Settings(openai_api_key="test"))
        await client.close()
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(
                    400, json={"error": {"code": "context_length_exceeded"}}
                )
            )
        ) as http:
            client.http = http
            with request("eval") as record:
                reply = await Agent(client).ask(
                    Question("Вопрос", None, history="я" * CONTEXT_LIMIT)
                )
            assert reply.reason == "context_limit" and not client.calls
            assert any(s["name"] == "context.check" for s in record["spans"])
            reply = await Agent(client).ask(Question("Как играть?", None))
            assert reply.reason == "context_limit" and len(client.calls) == 1
            assert reply.action == "error" and "Сократите" in reply.text

    asyncio.run(scenario())


def test_does_not_hide_fallback_in_merged_run():
    report = summary(RUNS / "agent.json")
    total = report["all_attempts"]
    assert report["n"] == 100 and total["n"] == 101
    assert total["api_errors"] == total["embedding_errors"] == total["fallbacks"] == 1
    assert total["embedding_calls"] == 253 and total["api_calls"] == 474
    assert total["tool_errors"] == 0 and total["tools"] == 260
    assert "e2e_p95_ms" in report and not any("ttft" in k for k in report)


def test_isolated_holdout(monkeypatch, tmp_path):
    monkeypatch.setattr(dataset, "HOLDOUT", tmp_path / "absent.csv")
    with pytest.raises(ValueError, match="не утверждена"):
        dataset.load_agent(split="holdout")
    assert len(dataset.rows_for("control")) == 20


def test_rag_fixed_round_and_replay():
    path = RUNS.parent / "improvement" / "rag.json"
    d = json.loads(path.read_text())
    assert d["metadata"]["prompt"] == HybridRag.prompt and not d["metadata"]["tools"]
    assert len(events(path)) == 100
    for result in d["results"].values():
        trace = result["trace"]
        assert sum(t["type"] == "model" for t in trace) <= 1
        assert all(t.get("tool") in (None, "search_rules", "search_symbols") for t in trace)
    assert asyncio.run(replay(path, ["002", "014", "040", "067"])) == 4


def test_judge_routing_and_citation_isolation():
    rows = report_data(RUNS / "agent.json")["rows"]
    answer = next(r for r in rows if r["result"]["action"] == "answer")
    clarification = next(r for r in rows if r["result"]["action"] == "clarify")
    answer["expected"] = clarification["expected"] = []
    inputs = judge_inputs([answer, clarification], {}, "balanced")
    assert inputs[answer["id"]][0]["content"] == PROMPT
    assert inputs[clarification["id"]][0]["content"] == V2
    data = json.loads(messages(answer, {}, GROUND)[1]["content"][-1]["text"])
    assert "Expected_response" not in data and "rules" not in data
    assert set(data["evidence"]) == {
        i for c in answer["result"]["citations"] for i in c["citation_ids"]
    }
    answer["result"]["trace"] = []
    with pytest.raises(ValueError, match="неполный трейс"):
        messages(answer, {}, GROUND)


def test_html_export_import(tmp_path):
    from evaluation.report import author_scores, read_grades

    data = report_data(RUNS / "agent.json")
    path = tmp_path / "votes.json"
    vote = {"vote": 1, "comment": "тест"}
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "runs": [data["run"], "other"],
                "holdout": {"H01": vote},
                "agent": {"003": vote, "004": {"vote": None}},
                "rag": {"003": {"vote": 0}},
            }
        )
    )
    assert author_scores(data, path) == {"003": 1}
    assert read_grades(data, path)["003"]["M01"] == 1
    with pytest.raises(ValueError, match="другому прогону"):
        read_grades(report_data(RUNS.parent / "improvement" / "rag.json"), path)


def test_refusal_report_separates_retrieval_and_decision(capsys):
    from evaluation.defense import explain_refusal, refusals

    refusals(RUNS / "agent.json")
    report = capsys.readouterr().out
    assert "Вопросов 100 · отказов 20 · лишних 3 · пропущено 3" in report
    assert report.count("Полный набор страниц в выдаче есть") == 2
    assert "Пояснение модели" not in report
    explain_refusal(
        {
            "reason": "no_evidence",
            "trace": [
                {"type": "tool", "status": "ok", "rule_ids": ["one", "one"]},
                {
                    "type": "model",
                    "gap": "edition_missing",
                    "missing_evidence": "Нет нужного модуля.",
                },
            ],
        }
    )
    detail = capsys.readouterr().out
    assert "уникальных фрагментов 1" in detail
    assert "Пояснение модели — Нет нужного модуля." in detail


def test_text_rag_ocr_only():
    from usecases.rag import TextRag

    class Backend:
        async def rules(self, query, scope):
            queries.append(query)
            return []

    class Model:
        async def chat(self, messages, tools):
            assert not tools
            content = json.dumps(messages, ensure_ascii=False)
            assert "image_url" not in content and "data:image" not in content
            assert "Оранжевый" in content and "Москва" in content
            return {"content": '{"action":"clarify","text":"Какой перегон?"}'}

    queries = []
    question = dataset.load_agent(["014"])["014"]
    assert question.context_photo and question.photo
    texts = {question.context_photo: "Оранжевый", question.photo: "Москва"}
    model = TextRag(Model(), Backend(), ocr=texts.__getitem__)
    reply = asyncio.run(model.ask(question))
    assert reply.action == "clarify" and reply.component_ids == []
    assert len(queries) == 1 and all(t in queries[0] for t in texts.values())
    assert [t.get("tool") for t in reply.trace] == ["ocr", "ocr", "search_rules", None]


def test_text_rag_ocr_failure():
    from usecases.rag import TextRag

    def unavailable(data):
        raise OSError

    question = dataset.load_agent(["003"])["003"]
    reply = asyncio.run(TextRag(None, ocr=unavailable).ask(question))
    assert reply.action == "error" and reply.reason == "ocr"
    assert reply.trace[0]["status"] == "error"


def test_archived_experiment_prompts_and_retries():
    runs = RUNS.parent
    for name in (
        "final/text-rag-visible.json",
        "final/text-rag-holdout.json",
        "improvement/photos/guidance/agent.json",
    ):
        meta = json.loads((runs / name).read_text())["metadata"]
        check_files(meta)
        with pytest.raises(ValueError, match="Промпт"):
            check_files({**meta, "prompt": meta["prompt"] + "!"})

    report = summary(runs / "final/v16-visible.json")
    assert report["n"] == 100 and report["timeouts"] == 0
    assert report["all_attempts"]["n"] == 103
    assert report["all_attempts"]["timeouts"] == 3
