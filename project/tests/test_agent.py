import asyncio
import json

import pytest

from domain.entities.dialog import Question
from domain.entities.errors import ProviderError
from domain.entities.search import Scope
from evaluation.dataset import load_agent
from infrastructure.config.settings import DATA
from infrastructure.rag.retriever import Retriever
from usecases.agent import MAX_STEPS, Agent, messages_for

UPRISING = Scope(edition="uprising", expansions=())


@pytest.fixture(scope="module")
def db():
    return Retriever(DATA / "dune")


class Script:
    """Тестовый клиент. Инструменты и проверка ссылок работают на настоящей базе."""

    def __init__(self, *responses):
        self.responses = iter(responses)
        self.count = 0

    async def chat(self, messages, tools):
        self.count += 1
        response = next(self.responses, None)
        assert response is not None, "Лишний вызов модели"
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


def test_unknown_edition_allows_a_supported_definition(db):
    question = Question("Кто такие дредноуты?", Scope(edition="dune"))
    script = Script(tool("search_rules", query="дредноуты"), answer("rise_of_ix.06.01"))
    result = ask(db, script, question)
    assert result.action == "answer"
    assert result.citations[0]["page"] == 6


@pytest.mark.parametrize("source", ["photo", "context_photo", None])
def test_shared_photo_guidance_only_with_images(db, source):
    def inspect(messages):
        expected = Agent.prompt + ("\n" + Agent.photo_guidance if source else "")
        assert messages[0] == {"role": "system", "content": expected}
        return {"content": '{"action":"clarify","text":"Что именно?"}'}

    data = {source: b"\xff\xd8\xff"} if source else {}
    question = Question("Что здесь?", UPRISING, **data)
    assert ask(db, Script(inspect), question).action == "clarify"


@pytest.mark.parametrize("action", ["clarify", "refuse"])
def test_photo_allows_immediate_decision(db, action):
    question = Question("Что здесь?", UPRISING, photo=b"\xff\xd8\xff")
    script = Script({"content": json.dumps({"action": action, "text": "Реплика"})})
    result = ask(db, script, question)
    assert result.action == action and script.count == 1
    assert not result.citations and not result.component_ids


@pytest.mark.parametrize("action", ["answer", "clarify", "refuse"])
def test_photo_rejects_unseen_citation(db, action):
    content = json.dumps({"action": action, "text": "Реплика", "citation_ids": ["unknown"]})
    response = {"content": content}
    result = ask(db, Script(response, response), load_agent(["003"])["003"])
    assert result.reason == "invalid_format" and not result.citations


def test_unknown_edition_does_not_force_extra_citations(db):
    question = Question("Что даёт Арракин?", Scope(edition="dune"))
    first, second = "imperium_reference.01.02", "uprising_reference.01.02"
    for keys in [(first,), (first, second)]:
        result = ask(db, Script(tool("search_rules", query="Арракин"), answer(*keys)), question)
        assert result.action == "answer" and len(result.citations) == len(keys)


def tool_rules(messages):
    docs = json.loads(messages[-1]["content"])["documents"]
    assert len(docs) == len({doc["document_id"] for doc in docs})
    return [
        dict(rule, document_id=doc["document_id"], editions=list(section["editions"]))
        for doc in docs
        for section in doc["sections"]
        for rule in section["rules"]
    ]


def test_agent_can_compare_editions_without_a_second_model(db):
    question = Question("Отличаются ли правила в разных изданиях?", Scope(edition="dune"))
    keys = ("imperium_reference.01.05", "uprising_reference.01.05")

    def compare(messages):
        context = json.loads(messages[1]["content"][-1]["text"])
        assert context["edition"] is None and "task" not in context
        assert set(context["available_editions"]) == {"imperium", "uprising"}
        assert "rules" not in context
        editions = {r["citation_id"]: r["editions"] for r in tool_rules(messages)}
        assert editions[keys[0]] == ["imperium"]
        assert editions[keys[1]] == ["uprising"]
        return answer(*keys)

    script = Script(tool("search_rules", query="Высший Совет"), compare)
    reply = ask(db, script, question)
    assert reply.action == "answer" and len(reply.citations) == 2
    assert script.count == 2


def test_agent_can_clarify_after_comparing_editions(db):
    cases = load_agent(["023", "058", "025"])
    assert cases["025"].scope.edition == "uprising"
    for key in ["023", "058"]:
        question = cases[key]
        assert question.scope == Scope(edition="dune")
        context = json.loads(messages_for(question)[1]["content"][-1]["text"])
        assert context["edition"] is None

    def clarify(messages):
        rules = tool_rules(messages)
        assert ["imperium"] in [r["editions"] for r in rules]
        assert ["uprising"] in [r["editions"] for r in rules]
        return {"content": '{"action":"clarify","text":"Какая у вас редакция?"}'}

    reply = ask(db, Script(tool("search_rules", query="Высший Совет"), clarify), cases["023"])
    assert [t.get("phase") for t in reply.trace] == ["agent", None, "agent"]
    assert reply.action == "clarify" and not reply.citations


def test_second_tool_depends_on_first(db):
    def follow(messages):
        rule = tool_rules(messages)[0]
        return tool("read_page", document_id=rule["document_id"], page=rule["page"])

    def finish(messages):
        assert messages[-1]["role"] == "tool"
        rules = tool_rules(messages)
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
    # Неверный ID не открывает страницу и не расходует раунд поиска.
    script = Script(
        *[tool("read_page", document_id="unknown", page=n + 1) for n in range(MAX_STEPS)]
    )
    reply = ask(db, script)
    assert reply.reason == "budget" and script.count == MAX_STEPS - 1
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


def test_recognisable_name_still_leaves_tool_choice_to_agent(db):
    question = Question("Что даёт Научная станция?", UPRISING)

    def choose(messages):
        assert len(messages) == 2
        context = json.loads(messages[1]["content"][-1]["text"])
        assert not {"evidence", "task", "symbol_lookup"} & context.keys()
        return tool("search_symbols", query="Научная станция")

    reply = ask(db, Script(choose, answer("uprising_reference.02.02")), question)
    assert [t.get("phase") or t["tool"] for t in reply.trace] == [
        "agent",
        "search_symbols",
        "agent",
    ]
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
    cases = load_agent(["002", "003", "026", "053", "055"])
    for key, question in cases.items():
        parts = messages_for(question)[1]["content"]
        context = json.loads(parts[-1]["text"])
        assert set(context) <= {
            "game",
            "rules",
            "available_editions",
            "question",
            "history",
            "edition",
            "expansions",
            "players",
        }
        assert bool(question.photo) == (key in ("002", "003"))
        if question.photo:
            assert parts[-2]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert cases["053"].history and cases["053"].scope.edition == "uprising"
    assert cases["055"].scope.expansions is None
    assert cases["026"].scope.edition == "dune" and not cases["026"].unsupported_edition


def test_photo_and_tools_are_available_in_the_same_context(db):
    photo = load_agent(["002"])["002"]

    def choose(messages):
        assert "data:image/jpeg" in str(messages)
        assert "component_prefix" not in json.loads(messages[1]["content"][-1]["text"])
        return tool("search_symbols", query="Отряд")

    def finish(messages):
        assert "data:image/jpeg" in str(messages)
        assert messages[-2]["role"] == "tool"
        evidence = json.loads(messages[-2]["content"])
        assert "data:image" not in messages[-2]["content"]
        assert evidence["symbols"][0]["id"] == "dune:icon:отряд"
        assert messages[-1]["role"] == "user"
        parts = messages[-1]["content"]
        assert parts[1]["text"] == "dune:icon:отряд"
        assert parts[2]["image_url"]["url"] == db.symbol_images["dune:icon:отряд"]
        return {
            "content": json.dumps(
                {
                    "action": "answer",
                    "text": "Проверка",
                    "citation_ids": ["uprising.20.18"],
                    "component_ids": ["dune:icon:отряд"],
                }
            )
        }

    reply = ask(db, Script(choose, finish), photo)
    assert reply.action == "answer" and reply.component_ids == ["dune:icon:отряд"]
    assert [t.get("phase") or t["tool"] for t in reply.trace] == [
        "agent",
        "search_symbols",
        "agent",
    ]
    assert reply.citations[0]["page"] == 20
    assert "data:image" not in str(reply)


def test_ambiguous_photo_stops_before_search(db):
    script = Script({"content": json.dumps({"action": "clarify", "text": "Какая из ячеек?"})})
    reply = ask(db, script, load_agent(["003"])["003"])
    assert script.count == 1 and reply.action == "clarify"
    assert not reply.citations


def test_reference_photos_are_scoped_deduplicated_and_limited(db):
    question = Question("А это?", UPRISING, context_photo=b"\xff\xd8\xff")
    first = tool("search_symbols", query="серый кубик")
    second = tool("search_symbols", query="два белых скрещенных меча")["tool_calls"][0]
    second["id"] = "parallel"
    first["tool_calls"].append(second)

    def finish(messages):
        assert [m["role"] for m in messages[2:]] == [
            "assistant",
            "tool",
            "tool",
            "user",
            "assistant",
            "tool",
        ]
        refs = messages[5]["content"][1:]
        keys = [p["text"] for p in refs[::2]]
        candidates = [s["id"] for m in messages[3:5] for s in json.loads(m["content"])["symbols"]]
        assert keys == list(dict.fromkeys(candidates))[:3]
        assert len(set(keys)) == 3
        assert [p["image_url"]["url"] for p in refs[1::2]] == [db.symbol_images[k] for k in keys]
        return answer("uprising.20.18")

    reply = ask(db, Script(first, tool("search_symbols", query="вода"), finish), question)
    assert reply.action == "answer"
    assert "data:image" not in str(reply.trace)


def test_missing_reference_is_skipped(db, monkeypatch):
    monkeypatch.setattr(db, "symbol_images", {})
    question = Question("Что здесь?", UPRISING, photo=b"\xff\xd8\xff")

    def finish(messages):
        assert messages[-1]["role"] == "tool"
        assert json.loads(messages[-1]["content"])["symbols"]
        return answer("uprising.20.18")

    assert (
        ask(db, Script(tool("search_symbols", query="отряд"), finish), question).action == "answer"
    )


def test_only_cited_symbols_and_their_corrections_become_sources(db):
    script = Script(
        tool("search_symbols", query="Конфликт"),
        {
            "content": json.dumps(
                {
                    "action": "answer",
                    "text": "Проверка",
                    "citation_ids": ["uprising.10.02"],
                    "component_ids": ["dune:card:образец_карты"],
                }
            )
        },
    )
    reply = ask(db, script, load_agent(["002"])["002"])
    assert reply.component_ids == []
    assert [doc["citation_ids"] for doc in reply.citations] == [["uprising.10.02"]]


def test_group_of_objects_does_not_force_clarification(db):
    question = Question("Чем отличаются эти два объекта?", UPRISING, photo=b"\xff\xd8\xff")
    script = Script(tool("search_rules", query="Стоимость ячеек"), answer("uprising.09.02"))
    reply = ask(db, script, question)
    assert script.count == 2 and reply.action == "answer" and reply.citations[0]["page"] == 9


def test_agent_can_ask_about_a_group_after_search(db):
    question = Question("Могу я воспользоваться этим?", UPRISING, photo=b"\xff\xd8\xff")
    clarify = {"content": '{"action":"clarify","text":"Вы про ячейку A или Б?"}'}
    script = Script(tool("search_rules", query="Стоимость ячеек"), clarify)
    reply = ask(db, script, question)
    assert script.count == 2 and reply.action == "clarify"
    assert reply.text == "Вы про ячейку A или Б?" and not reply.citations


def test_public_text_preserves_citations_and_rejects_empty_results(db):
    from usecases.agent import public_text

    assert public_text("До броска (adventure_road.14.03).") == "До броска."
    assert public_text("Да [citation_id:inis.04.09].") == "Да."
    assert public_text("Да (abc.02.04, abc.05.01)!") == "Да!"
    assert public_text("Страница 14.03, ещё 2 карты.") == "Страница 14.03, ещё 2 карты."
    with pytest.raises(ValueError):
        public_text("(adventure_road.14.03)")
    valid = {
        "content": 'Лишняя строка\n{"action":"answer","text":"Да (uprising.09.02).","citation_ids":["uprising.09.02"]}'
    }
    reply = ask(db, Script(tool("search_rules", query="Стоимость ячеек"), valid))
    assert reply.text == "Да." and reply.citations[0]["page"] == 9
    bogus = {"content": valid["content"].replace("uprising.09.02", "bad.04.01")}
    assert ask(db, Script(bogus, bogus)).reason == "invalid_format"
    ambiguous = {"content": valid["content"] + '\n{"action":"refuse","text":"Нет"}'}
    assert ask(db, Script(ambiguous, ambiguous)).reason == "invalid_format"


def test_large_batch_keeps_first_three_distinct_queries(db):
    calls = []
    for query in ("Стоимость ячеек", "Стоимость ячеек", "Арракин", "Шпион", "Вода"):
        call = tool("search_rules", query=query)["tool_calls"][0]
        call["id"] = str(len(calls))
        calls.append(call)

    def check(messages):
        assert [c["id"] for c in messages[2]["tool_calls"]] == ["0", "2", "3"]
        assert [m["tool_call_id"] for m in messages[3:]] == ["0", "2", "3"]
        return answer("uprising.09.02")

    result = ask(db, Script({"tool_calls": calls}, check))
    assert result.action == "answer"
    assert sum(e["type"] == "tool" for e in result.trace) == 3
    assert all(e["status"] != "invalid_format" for e in result.trace)


def test_parallel_search_keeps_order_and_stops_repeat_search(db, monkeypatch):
    queries = []
    barrier = asyncio.Barrier(2)
    original = db.rules

    async def lookup(query, scope):
        queries.append(query)
        await asyncio.wait_for(barrier.wait(), timeout=1)
        return await original(query, scope)

    monkeypatch.setattr(db, "rules", lookup)
    first = tool("search_rules", query="Стоимость ячеек")
    second = tool("search_rules", query="Арракин")
    second["tool_calls"][0]["id"] = "other"
    batch = {"tool_calls": first["tool_calls"] + second["tool_calls"]}

    def check(messages):
        assert [x.get("tool_call_id") for x in messages if x["role"] == "tool"] == [
            "test",
            "other",
        ]
        return answer("uprising.09.02")

    reply = ask(db, Script(batch, first, check))
    assert reply.action == "answer" and len(queries) == 2
    assert [s["step"] for s in reply.trace if s["type"] == "tool"] == [1, 1]
    assert any(e["status"] == "search_stopped" for e in reply.trace)


def test_symbol_alias_is_only_resolved_for_one_exact_match():
    assert Agent._symbol_ids(["a:symbol:x"], ["a:icon:x"]) == ["a:icon:x"]
    assert Agent._symbol_ids(["a:symbol:x"], ["a:icon:x", "a:token:x"]) == ["a:symbol:x"]


def test_valid_answer_is_final_even_with_a_review_capable_client(db):
    class Model(Script):
        async def review(self, messages):
            pytest.fail("Повторная проверка не нужна")

    script = Model(tool("search_rules", query="Стоимость ячеек"), answer("uprising.09.02"))
    reply = ask(db, script)
    assert reply.text == "Проверка" and reply.action == "answer"
    assert script.count == 2
    assert [t["status"] for t in reply.trace] == ["tools", "ok", "answer"]


def test_temporary_chat_error_retries_once_on_same_model(db):
    def fail(messages):
        raise ProviderError("ReadTimeout", retryable=True)

    script = Script(tool("search_rules", query="Стоимость ячеек"), fail, answer("uprising.09.02"))
    result = ask(db, script)
    assert result.action == "answer" and script.count == 3
    assert result.trace[-2]["status"] == "ReadTimeout"
    assert result.trace[-1]["phase"] == "agent"
    assert ask(db, Script(fail, fail)).reason == "ReadTimeout"


def test_invalid_answer_can_recover_by_calling_tools(db):
    key = "uprising.09.02"
    result = ask(
        db, Script(answer(key), tool("search_rules", query="Стоимость ячеек"), answer(key))
    )
    assert result.action == "answer"
    assert result.citations[0]["citation_ids"] == [key]
    assert [t["status"] for t in result.trace] == ["invalid_format", "tools", "ok", "answer"]


def test_card_id_cannot_be_a_rule_source(db):
    script = Script(
        tool("search_rules", query="Стоимость ячеек"),
        answer("dune:card:пример", "uprising.09.02"),
        answer("dune:card:пример"),
    )
    reply = ask(db, script, load_agent(["002"])["002"])
    assert reply.reason == "invalid_format" and not reply.citations


def test_no_game_means_no_tools_or_rule_answers(db):
    q = Question("Какая карта?", None)
    script = Script(
        answer("uprising.09.02"), {"content": '{"action":"clarify","text":"Какая игра?"}'}
    )
    reply = ask(db, script, q)
    assert reply.action == "clarify" and not reply.citations
    assert all(t["phase"] == "agent" for t in reply.trace)


def test_rule_budget_counts_batches_and_allows_reading_after_three_queries(db):
    def batch(*queries):
        calls = [tool("search_rules", query=q)["tool_calls"][0] for q in queries]
        for i, call in enumerate(calls):
            call["id"] = f"q{i}"
        return {"tool_calls": calls}

    script = Script(
        tool("search_rules", query="Стоимость ячеек"),
        tool("read_page", document_id="uprising", page=9),
        batch(" стоимость  ЯЧЕЕК ", "Арракин", "Научная станция"),
        {
            "tool_calls": batch("Четвёртый запрос")["tool_calls"]
            + tool("read_page", document_id="uprising_reference", page=2)["tool_calls"]
        },
        answer("uprising_reference.02.02"),
    )
    reply = ask(db, script)
    assert reply.action == "answer"
    assert [e["tool"] for e in reply.trace if e["type"] == "tool"] == [
        "search_rules",
        "read_page",
        "search_rules",
        "search_rules",
        "read_page",
    ]


@pytest.mark.parametrize("action,limit", [("answer", 300), ("clarify", 150), ("refuse", 150)])
def test_reply_length_limit_and_retry(db, action, limit):
    def message(n):
        return {
            "content": json.dumps(
                {
                    "action": action,
                    "text": "Я" * n,
                    "citation_ids": ["uprising.09.02"] if action == "answer" else [],
                }
            )
        }

    sequence = [tool("search_rules", query="Стоимость ячеек")] if action == "answer" else []
    result = ask(db, Script(*sequence, message(limit + 1), message(limit)))
    assert result.action == action and result.text == "Я" * limit
    assert result.trace[-2]["status"] == "invalid_format"
    failed = ask(db, Script(*sequence, message(limit + 1), message(limit + 1)))
    assert failed.reason == "invalid_format"


def test_duplicate_text_cannot_replace_clarification_with_observations(db):
    guess = {"content": '{"action":"clarify","text":"Какая область?","text":"Внутреннее описание"}'}
    fixed = {"content": '{"action":"clarify","text":"Какую ячейку вы имеете в виду?"}'}
    result = ask(db, Script(guess, fixed), load_agent(["003"])["003"])
    assert result.action == "clarify" and "ячейку" in result.text
    assert "описание" not in result.text and len(result.trace) == 2


def test_previous_and_current_photo_reach_agent_together(db):
    import base64

    q = Question(
        "",
        UPRISING,
        history="Исходный вопрос",
        photo=b"\xff\xd8\xffnew",
        context_photo=b"\xff\xd8\xffold",
    )

    def choose(messages):
        parts = messages[1]["content"]
        assert [parts[0]["text"], parts[2]["text"]] == ["Фото из истории", "Фото вопроса"]
        images = [
            base64.b64decode(p["image_url"]["url"].split(",")[1])
            for p in parts
            if p["type"] == "image_url"
        ]
        assert images == [q.context_photo, q.photo]
        context = json.loads(parts[-1]["text"])
        assert context["history"] == q.history and context["question"] == ""
        assert "task" not in context
        return tool("search_rules", query="Стоимость ячеек")

    model = Script(choose, answer("uprising.09.02"))
    result = ask(db, model, q)
    assert result.action == "answer" and model.count == 2


def test_empty_search_allows_reformulation(db):
    script = Script(
        tool("search_rules", query="xxxyyy"),
        tool("search_rules", query="Стоимость ячеек"),
        answer("uprising.09.02"),
    )
    result = ask(db, script)
    searches = [e for e in result.trace if e.get("tool") == "search_rules"]
    assert len(searches) == 2 and not searches[0]["rule_ids"]
    assert result.action == "answer"


def test_direct_refusal_needs_no_tools_or_verification(db):
    script = Script({"content": '{"action":"refuse","text":"Ход выбираете вы."}'})
    result = ask(db, script)
    assert result.action == "refuse" and len(result.trace) == 1 and script.count == 1


def test_strategy_photo_refusal_is_immediate_even_without_text(db):
    response = {"content": '{"action":"refuse","reason":"strategy"}'}
    reply = ask(db, Script(response), Question("Какой ход лучше?", UPRISING, photo=b"\xff\xd8\xff"))
    assert reply.action == "refuse" and len(reply.trace) == 1
    assert "Решение о ходе" in reply.text


def test_no_evidence_refusal_does_not_show_unconfirmed_advice(db):
    response = {"content": '{"action":"refuse","reason":"no_evidence","text":"Сделайте ход."}'}
    reply = ask(db, Script(tool("search_rules", query="Стоимость ячеек"), response))
    assert reply.action == "refuse" and "Сделайте" not in reply.text
    assert [t.get("phase") for t in reply.trace] == ["agent", None, "agent"]


def test_length_repair_keeps_original_context_and_validates_sources_again(db):
    key = "uprising.09.02"
    long = {"content": json.dumps({"action": "answer", "text": "Да. " * 90, "citation_ids": [key]})}

    def fix(messages):
        assert messages[-2] == {"role": "assistant", "content": long["content"]}
        assert "300" in messages[-1]["content"]
        assert messages[-3]["role"] == "tool"
        return answer(key)

    lookup = tool("search_rules", query="Стоимость ячеек")
    reply = ask(db, Script(lookup, long, fix))
    assert reply.action == "answer" and reply.citations[0]["citation_ids"] == [key]
    assert [t["phase"] for t in reply.trace if t["type"] == "model"] == ["agent"] * 3
    bad = ask(db, Script(lookup, long, answer("unknown")))
    assert bad.reason == "invalid_format" and not bad.citations


def test_repeated_symbol_lookup_cannot_loop(db):
    lookup = tool("search_symbols", query="неизвестный значок")
    reply = ask(
        db, Script(lookup, lookup, {"content": '{"action":"refuse","reason":"no_evidence"}'})
    )
    assert reply.action == "refuse"
    assert sum(t.get("tool") == "search_symbols" for t in reply.trace) == 1


def test_single_retry_cannot_leak_invalid_photo_output(db):
    q = Question("Что здесь?", UPRISING, photo=b"\xff\xd8\xff")
    response = {"content": '{"action":"clarify","text":"https://bad.invalid"}'}
    reply = ask(db, Script(response, response), q)
    assert reply.reason == "invalid_format" and "https" not in reply.text
    assert [event["phase"] for event in reply.trace] == ["agent", "agent"]


def test_compact_search_preserves_explicit_reads_and_citations(db):
    seen = []

    def reread(messages):
        payloads = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        first, second = payloads

        def rules(payload):
            return [r for d in payload["documents"] for s in d["sections"] for r in s["rules"]]

        assert all("text" in r for r in rules(first))
        repeated = next(r for r in rules(second) if r.get("already_shown"))
        assert repeated["citation_id"] in {r["citation_id"] for r in rules(first)}
        seen.append(repeated["citation_id"])
        return tool("read_rules", ids=seen)

    def finish(messages):
        payload = json.loads(messages[-1]["content"])
        assert payload["documents"][0]["sections"][0]["rules"][0]["text"]
        return answer(*seen)

    async def scenario():
        agent = Agent(
            Script(
                tool("search_rules", query="Агент"),
                tool("search_rules", query="Агент."),
                reread,
                finish,
            ),
            db,
            db.documents,
        )
        agent.compact_search = True
        reply = await agent.ask(Question("Вопрос", UPRISING))
        assert reply.action == "answer" and reply.citations[0]["citation_ids"] == seen

    asyncio.run(scenario())


def test_gap_description_only_in_local_eval(db):
    from infrastructure.telemetry import public_steps, request, result_fields

    response = {
        "content": json.dumps(
            {
                "action": "refuse",
                "reason": "no_evidence",
                "gap": "condition_missing",
                "missing_evidence": "Проверка приватности " + "x" * 250,
            }
        )
    }
    for channel in ("telegram", "eval"):
        script = Script(tool("search_rules", query="Стоимость ячеек"), response)
        with request(channel) as record:
            reply = ask(db, script)
            record.update(result_fields(reply, []))
        assert script.count == 2 and reply.reason == "no_evidence"
        assert record["rules_seen"] == len(set(reply.trace[1]["rule_ids"])) > 0
        assert record["search_status"] == "hits"
        assert record["gap"] == "condition_missing"
        assert "условие" in record["refusal_explanation"]
        root = next(s for s in record["spans"] if s["name"] == "question")
        assert root["gap"] == record["gap"] and root["rules_seen"] == record["rules_seen"]
        assert "Проверка приватности" not in str([reply.text, record, public_steps(reply.trace)])
        if channel == "eval":
            assert len(reply.trace[-1]["missing_evidence"]) == 160
        else:
            assert "Проверка приватности" not in str(reply.trace)


def test_refusal_trace_distinguishes_empty_from_skipped_and_ignores_invalid_gap(db):
    from infrastructure.telemetry import result_fields

    response = {
        "content": json.dumps(
            {
                "action": "refuse",
                "reason": "no_evidence",
                "gap": "непроверенный текст",
                "missing_evidence": {},
            }
        )
    }
    reply = ask(db, Script(tool("search_rules", query="xxxyyy"), response))
    fields = result_fields(reply, [])
    assert fields["gap"] == "unspecified" and fields["search_status"] == "empty"
    assert fields["rules_seen"] == 0 and "непроверенный" not in str([reply, fields])
    reply = ask(db, Script({"content": '{"action":"refuse","reason":"strategy"}'}))
    fields = result_fields(reply, [])
    assert "gap" not in fields and fields["search_status"] == "not_run"
    assert "выбору хода" in fields["refusal_explanation"]


def test_private_gap_not_accepted_in_answer_or_clarification(db):
    for action in ("answer", "clarify"):
        message = {
            "content": json.dumps({"action": action, "text": "Вопрос", "gap": "rule_missing"})
        }
        reply = ask(db, Script(message, message))
        assert reply.reason == "invalid_format"
