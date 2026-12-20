import asyncio
import json

import pytest

from domain.entities.dialog import Question
from domain.entities.search import Scope
from evaluation.runner import load_cases
from infrastructure.config.settings import DATA
from infrastructure.rag.retriever import Retriever
from usecases.agent import MAX_STEPS, Agent, messages_for

UPRISING = Scope(edition="uprising", expansions=())


@pytest.fixture(scope="module")
def db():
    return Retriever(DATA)


class Script:
    """Тестовый клиент. Инструменты и проверка ссылок работают на настоящей базе."""

    def __init__(self, *responses):
        self.responses = iter(responses)
        self.count = 0

    async def chat(self, messages, tools):
        self.count += 1
        response = next(self.responses)
        return response(messages) if callable(response) else response


def tool(name, **args):
    return {
        "tool_calls": [
            {
                "id": "test",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ]
    }


def answer(*keys):
    return {"content": json.dumps({"action": "answer", "text": "Проверка", "citation_ids": keys})}


def ask(db, script, question=None):
    return asyncio.run(
        Agent(script, db, db.documents).ask(question or Question("Вопрос", UPRISING))
    )


def test_second_tool_depends_on_first(db):
    def follow(messages):
        rule = json.loads(messages[-1]["content"])["rules"][0]
        return tool("read_page", document_id=rule["document_id"], page=rule["page"])

    def finish(messages):
        rules = json.loads(messages[-1]["content"])["rules"]
        assert [r["citation_id"] for r in rules][:2] == ["uprising.09.01", "uprising.09.02"]
        return answer(rules[1]["citation_id"])

    result = ask(db, Script(tool("search_rules", query="Стоимость ячеек"), follow, finish))
    assert result.action == "answer" and result.citations[0]["page"] == 9


@pytest.mark.parametrize("permanent", [True, False])
def test_retry_once(db, monkeypatch, permanent):
    original = db.rules
    count = 0

    async def flaky(*args):
        nonlocal count
        count += 1
        if permanent or count == 1:
            raise TimeoutError
        return await original(*args)

    monkeypatch.setattr(db, "rules", flaky)
    script = Script(
        tool("search_symbols", query="Научная станция"),
        tool("search_rules", query="Стоимость ячеек"),
        answer("uprising.09.02"),
    )
    reply = ask(db, script)
    assert count == 2
    events = [t for t in reply.trace if t["type"] == "tool"]
    assert events[0]["tool"] == "search_symbols" and events[0]["status"] == "ok"
    assert [t["attempt"] for t in events if t["tool"] == "search_rules"] == [1, 2]
    assert reply.action == ("error" if permanent else "answer")


def test_budget_ends_loop(db):
    script = Script(*[tool("search_rules", query="агент")] * MAX_STEPS)
    reply = ask(db, script)
    assert reply.reason == "budget" and script.count == MAX_STEPS
    assert not reply.citations


def test_new_edition_overrides_history(db):
    # Обновлённые условия передаются текущим запросом вместо старой редакции.
    question = Question(
        "Поправка, играем в Восстание. Что даёт Научная станция?",
        UPRISING,
        history="Пользователь: У нас базовая Империя.\nАссистент: На станции дают 3 карты.",
    )

    def finish(messages):
        matches = json.loads(messages[-1]["content"])
        assert [x["source_ids"] for x in matches["symbols"]] == [["uprising_reference.02.02"]]
        return answer("uprising_reference.02.02")

    reply = ask(db, Script(tool("search_symbols", query="Научная станция"), finish), question)
    assert reply.action == "answer"


def test_reject_unseen_citation_and_repair(db):
    script = Script(
        tool("search_rules", query="Кольцо с печаткой"),
        answer("imperium.09.02"),
        answer("uprising.20.12"),
    )
    reply = ask(db, script)
    assert script.count == 3
    assert [source["page"] for source in reply.citations] == [20, 5]
    assert [source["citation_ids"] for source in reply.citations] == [
        ["uprising.20.12"],
        ["faq.05.03"],
    ]


def test_empty_answer_does_not_pass_format(db):
    reply = ask(db, Script(answer(), answer()))
    assert reply.action == "error" and reply.reason == "invalid_format"


def test_input_limits():
    for value in ("", "x" * 2001):
        with pytest.raises(ValueError):
            Question(value, UPRISING)
    for data in (b"not an image", b"\xff\xd8\xff" + bytes(10 * 1024**2)):
        with pytest.raises(ValueError):
            Question("Что здесь?", UPRISING, photo=data)


def test_visible_inputs(db):
    cases = load_cases()
    assert list(cases) == ["002", "003", "026", "053", "055"]
    for key, question in cases.items():
        if key == "026":
            assert ask(db, Script(), question).action == "refuse"
            continue
        parts = messages_for(question, db)[1]["content"]
        context = json.loads(parts[-1]["text"])
        assert set(context) <= {
            "question",
            "history",
            "edition",
            "expansions",
            "players",
            "icon_guide",
        }
        assert bool(question.photo) == (key in ("002", "003"))
        if question.photo:
            assert parts[-2]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert cases["053"].history
    assert cases["055"].scope.expansions == ("bloodlines",)


def test_photo_read_once_followed_by_real_symbol_lookup(db):
    photo = load_cases()["002"]

    def read(messages):
        assert "data:image/jpeg" in str(messages)
        return {
            "content": json.dumps(
                {
                    "action": "inspect",
                    "object": "Карта",
                    "text": "Наймите [Отряд]",
                    "symbols": ["Отряд"],
                }
            )
        }

    def finish(messages):
        assert "data:image" not in str(messages)
        evidence = json.loads(messages[-1]["content"])["symbol_lookup"]
        assert evidence["symbols"][0]["id"] == "dune:icon:отряд"
        return answer("uprising.20.18")

    reply = ask(db, Script(read, finish), photo)
    assert reply.action == "answer"
    assert reply.trace[0]["phase"] == "photo"
    assert reply.trace[1]["tool"] == "search_symbols"
    assert reply.citations[0]["page"] == 20
    assert "data:image" not in str(reply)


def test_ambiguous_photo_stops_before_search(db):
    script = Script({"content": json.dumps({"action": "clarify", "text": "Какая из ячеек?"})})
    reply = ask(db, script, load_cases()["003"])
    assert script.count == 1 and reply.action == "clarify"
    assert not reply.citations


def test_direct_symbol_definition_is_retained(db):
    script = Script(
        {
            "content": json.dumps(
                {
                    "action": "inspect",
                    "kind": "card",
                    "object": "Образец карты",
                    "text": "[Конфликт]",
                    "symbols": ["Конфликт"],
                }
            )
        },
        answer("uprising.10.02"),
    )
    reply = ask(db, script, load_cases()["002"])
    assert reply.component_ids == ["dune:card:образец_карты"]
    assert {key for doc in reply.citations for key in doc["citation_ids"]} == {
        "uprising.10.02",
        "bloodlines.05.03",
    }


def test_unselected_location_overrides_model_guess(db):
    script = Script(
        {
            "content": json.dumps(
                {
                    "action": "inspect",
                    "kind": "board",
                    "targets": ["A", "Б"],
                    "selected": False,
                    "text": "Возможно, Б",
                }
            )
        }
    )
    reply = ask(db, script, load_cases()["003"])
    assert reply.action == "clarify"
    assert script.count == 1
