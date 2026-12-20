import asyncio
import json

import httpx
import pytest

from domain.entities.dialog import Question
from domain.entities.errors import ProviderError
from evaluation import dataset
from evaluation.dashboard import events, summary
from evaluation.judge import GROUND, PROMPT, V2, judge_inputs, messages
from evaluation.replay import replay
from evaluation.report import report_data
from evaluation.submission import RUNS
from infrastructure.clients.context import CONTEXT_LIMIT, IMAGE_RESERVE, check_context, estimate
from infrastructure.clients.models import ModelClient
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
