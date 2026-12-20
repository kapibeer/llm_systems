import asyncio
import json

import pytest

from domain.catalog import GAMES, family_for
from domain.entities.search import Scope, SearchResult
from evaluation.dataset import load_agent, question, visible_rows
from infrastructure.config.settings import DATA, ROOT
from infrastructure.db.qdrant.chunk_repository import QdrantChunkRepository
from infrastructure.rag.retriever import Retriever
from usecases.search import Search, SearchUseCase, grouped_output


@pytest.fixture(scope="module")
def db():
    return Retriever(DATA / "dune")


@pytest.mark.parametrize(
    "question_id,expected",
    [
        ("001", {"bloodlines.04.01", "bloodlines.04.03"}),
        ("021", {"bloodlines.05.01"}),
        ("058", {"imperium_reference.02.04", "uprising_reference.02.03"}),
    ],
)
def test_search_rules_includes_component_context(db, question_id, expected):
    question = load_agent([question_id])[question_id]
    search = SearchUseCase(db, question.scope)
    args = Search(query=question.text).model_dump_json()
    result = asyncio.run(search.run("search_rules", args))
    ids = [r.citation_id for r in result.rules]
    assert expected <= set(ids) <= set(db.allowed(question.scope))
    assert ids == list(search.seen)


def test_component_rules_keep_example_and_respect_scope(db):
    question = load_agent(["001"])["001"]
    rules = db.component_rules(question.text, question.scope)
    assert {"bloodlines.04.01", "bloodlines.04.03"} <= {r.citation_id for r in rules}
    base = db.component_rules(question.text, Scope(edition="dune", expansions=()))
    assert all(r.document_id != "bloodlines" for r in base)


def test_supporting_rules_respect_expansions(db):
    question = load_agent(["021"])["021"]
    ids = ["uprising.20.33"]
    full = db.supporting_rules(question.text, question.scope, ids)
    base = Scope(edition="uprising", expansions=())
    limited = db.supporting_rules(question.text, base, ids)
    assert "bloodlines.05.01" in {r.citation_id for r in full}
    assert all(r.citation_id in db.allowed(base) and r.document_id != "bloodlines" for r in limited)


def test_description_keeps_matching_editions_and_player_count(db):
    question = load_agent(["058"])["058"]
    rules = db.component_by_description(question.text, Scope(edition="dune", players=3))
    assert {r.citation_id for r in rules} == {
        "imperium_reference.02.04",
        "uprising_reference.02.03",
    }


def test_component_by_description_matches_inflected_title():
    question = load_agent(["015"])["015"]
    db = Retriever(DATA / "ticket_to_ride")
    rules = db.component_by_description(question.text, question.scope)
    assert "ttr_europe.03.08" in {r.citation_id for r in rules}


def test_dune_integrity(db):
    assert (len(db.documents), len(db.chunks), len(db.symbols)) == (11, 538, 202)
    for doc in db.documents.values():
        assert (ROOT.parent / doc.file).is_file()
    for c in db.chunks.values():
        assert 1 <= c.page <= db.documents[c.document_id].pages
        assert not c.correction_id or c.correction_id in db.chunks
        assert set(c.related_ids + c.corrects) <= db.chunks.keys()
    for s in db.symbols:
        assert s.source_ids and set(s.source_ids) <= db.chunks.keys()


@pytest.mark.parametrize(
    "edition,expected",
    [("imperium", "imperium_reference.02.03"), ("uprising", "uprising_reference.02.02")],
)
def test_station_has_distinct_editions(db, edition, expected):
    scope = Scope(edition=edition, expansions=(), players=4)
    [symbol] = asyncio.run(db.find_components(["Научная станция"], scope))[0]
    assert symbol.name == "Научная станция"
    assert symbol.source_ids == [expected]
    assert asyncio.run(db.rules("Научная станция", scope))[0].citation_id == expected
    assert not db.page("immortality", 16, scope)
    assert not db.page("uprising_six", 4, scope)
    assert not db.page("bloodlines", 5, scope)
    assert not db.page("uprising_solo", 3, scope)
    assert "faq.05.04" not in db.allowed(scope)


def test_symbols_and_related_rules(db):
    search = SearchUseCase(db, Scope(edition="uprising", expansions=("bloodlines",)))
    found = asyncio.run(
        search.run("search_symbols", '{"query":"серый кубик | два белых скрещенных меча"}')
    )
    assert {"dune:icon:отряд", "dune:icon:конфликт"} <= {s.id for s in found.symbols}
    assert "bloodlines.05.03" in search.seen
    assert "immortality.16.01" not in search.seen
    for term in ("сброс карты интриги", "удаление карты интриги"):
        assert db.components(term, search.scope)[0].id == "dune:icon:сброс_интриги"


def test_errata_and_see_also(db):
    scope = Scope(edition="uprising")
    ring = asyncio.run(db.rules("Кольцо с печаткой", scope, 1))
    assert [r.citation_id for r in ring] == ["uprising.20.12", "faq.05.03"]
    assert db.by_ids(["faq.01.05"], scope)[1].citation_id == "faq.02.17"
    assert db.by_ids(["imperium.09.01"], scope) == []


def test_reject_out_of_scope_tools(db):
    search = SearchUseCase(db, Scope(edition="uprising"))
    for name, args in [
        ("read_rules", '{"ids":["imperium.09.01"]}'),
        ("read_page", '{"document_id":"imperium","page":9}'),
        ("read_page", '{"document_id":"../../private","page":2}'),
        ("unknown", "{}"),
        ("search_rules", '{"query":" "}'),
        ("search_rules", '{"query":"шпион","edition":"imperium"}'),
    ]:
        with pytest.raises(ValueError):
            asyncio.run(search.run(name, args))
    assert not search.seen


def test_vector_build_resumes_and_filters(db, tmp_path):
    class Embeddings:
        async def embed(self, texts):
            return [[1.0, 0.0] if "Восстание" in text else [0.0, 1.0] for text in texts]

    keys = ["imperium.09.01", "uprising.09.01"]
    index = QdrantChunkRepository(
        tmp_path, Embeddings(), "test", {k: db.chunks[k] for k in keys}, family="test"
    )
    try:
        assert asyncio.run(index.build(batch_size=1)) == 2
        assert asyncio.run(index.build()) == 0
        assert asyncio.run(index.search("Восстание", {keys[0]}, 2)) == keys[:1]
    finally:
        index.close()


def test_neighbors_keep_primary_order_and_respect_scope(db):
    allowed = db.allowed(Scope(edition="uprising", expansions=()))
    first = "uprising_reference.02.02"
    second = "uprising_reference.02.03"
    before = "uprising_reference.02.01"
    primary = db.evidence([first, second], allowed)
    found = db._with_neighbors(primary, allowed)
    ids = [r.citation_id for r in found]
    assert found[: len(primary)] == primary
    assert before in ids and len(ids) == len(set(ids))
    assert set(ids) <= allowed
    filtered = db._with_neighbors(primary, allowed - {before})
    assert before not in {r.citation_id for r in filtered}
    assert db._with_neighbors([], allowed) == []


def test_neighbors_do_not_cross_documents_or_unrelated_pages(db):
    for key, neighbors in db.neighbors.items():
        item = db.chunks[key]
        assert len(neighbors) <= 2
        for other in neighbors:
            adjacent = db.chunks[other]
            assert item.document_id == adjacent.document_id
            assert item.page == adjacent.page or item.title == adjacent.title
            assert key in db.neighbors[other]


def test_local_fallback_does_not_change_scope_or_swallow_auth_errors(db, monkeypatch):
    from domain.entities.errors import ProviderError
    from infrastructure import telemetry
    from infrastructure.rag import retriever

    class SlowVectors:
        async def search(self, *args):
            await asyncio.sleep(10)

    class Denied:
        async def search(self, *args):
            raise ProviderError("http_401")

    scope = Scope(edition="uprising", expansions=())
    monkeypatch.setattr(db, "vectors", SlowVectors())
    monkeypatch.setattr(retriever, "VECTOR_TIMEOUT", 0.01)
    with telemetry.request("eval") as trace:
        result = asyncio.run(db.rules("Научная станция", scope))
    assert result[0].citation_id == "uprising_reference.02.02"
    assert all(r.citation_id in db.allowed(scope) for r in result)
    assert any(e.get("fallback") == "bm25" for e in trace["spans"])
    with pytest.raises(TimeoutError):
        asyncio.run(db.rules("zzzqqq", scope))
    monkeypatch.setattr(db, "vectors", Denied())
    with pytest.raises(ProviderError, match="401"):
        asyncio.run(db.rules("Научная станция", scope))


def test_m06_entities_exist_and_can_be_found_in_player_scope():
    games = {name: Retriever(DATA / name) for name in GAMES}
    ids = [s.id for db in games.values() for s in db.symbols]
    assert len(set(ids)) == len(ids)
    for row in visible_rows().values():
        if row["M06_applicable"] != "true":
            continue
        scope = question(row).scope
        db = games[family_for(scope.edition)]
        symbols = {s.id: s for s in db.symbols}
        for key in json.loads(row["Expected_component_ids"]):
            assert key in symbols, (row["Id"], key)
            found = asyncio.run(db.find_components([symbols[key].name], scope))[0]
            assert key in {s.id for s in found}, (row["Id"], key)


def test_grouped_output_keeps_shared_and_edition_specific_rules(db):
    scope = Scope(edition="dune")
    rules = db.by_ids(["bloodlines.05.03", "imperium.09.01", "uprising.20.12"], scope)
    assert any(r.correction_id for r in rules)
    shared = next(r for r in rules if len(r.editions) == 2)
    single = shared.model_copy(update={"citation_id": "test", "editions": ["uprising"]})
    result = SearchResult(rules=[*rules, single])
    data = json.loads(grouped_output(result))
    docs = data["documents"]
    assert len(docs) == len({r.document_id for r in result.rules})
    combined = next(d for d in docs if d["document_id"] == shared.document_id)
    assert len(combined["sections"]) == 2
    restored = [
        dict(
            r, document_id=d["document_id"], document=d["document"], editions=sorted(s["editions"])
        )
        for d in docs
        for s in d["sections"]
        for r in s["rules"]
    ]
    assert len(restored) == len(result.rules)
    assert {r["citation_id"]: r for r in restored} == {
        r.citation_id: dict(r.model_dump(exclude_none=True), editions=sorted(r.editions))
        for r in result.rules
    }


def test_symbol_search_batches_cross_language_queries_and_respects_scope(tmp_path):
    db = Retriever(DATA / "ticket_to_ride")
    ids = ["ttr_europe:card:локомотив", "ttr_europe:component:станция", "ttr_usa:card:локомотив"]
    batches = []

    class Embeddings:
        async def embed(self, texts):
            batches.append(texts)
            return [
                [1.0, 0.0] if "locomotive" in t or "Локомотив" in t else [0.0, 1.0] for t in texts
            ]

    index = QdrantChunkRepository(
        tmp_path,
        Embeddings(),
        "test",
        {s.id: s for s in db.symbols if s.id in ids},
        family="symbols",
    )
    try:
        assert asyncio.run(index.build()) == 3
        assert asyncio.run(index.build()) == 0
        db.symbol_vectors = index
        scope = Scope(edition="ttr_europe")
        results = asyncio.run(db.find_components(["locomotive", "station", "Станция"], scope))
        assert batches[1:] == [["locomotive", "station"]]
        assert [x[0].id for x in results] == [ids[0], ids[1], ids[1]]
        assert all(ids[-1] != s.id for r in results for s in r)
        for group in results:
            for symbol in group:
                assert set(symbol.source_ids) <= db.allowed(scope)
    finally:
        index.close()


def test_symbol_search_falls_back_to_bm25_for_transient_failures(db, monkeypatch):
    from domain.entities.errors import ProviderError

    class Offline:
        async def search_many(self, *args):
            raise TimeoutError

    class Denied:
        async def search_many(self, *args):
            raise ProviderError("http_401")

    scope = Scope(edition="uprising")
    monkeypatch.setattr(db, "symbol_vectors", Offline())
    found = asyncio.run(db.find_components(["серый кубик"], scope))
    assert found[0][0].id == "dune:icon:отряд"
    with pytest.raises(TimeoutError):
        asyncio.run(db.find_components(["xxxyyy"], scope))
    monkeypatch.setattr(db, "symbol_vectors", Denied())
    with pytest.raises(ProviderError, match="401"):
        asyncio.run(db.find_components(["серый кубик"], scope))


def test_each_symbol_description_can_name_its_own_edition(monkeypatch):
    db = Retriever(DATA / "ticket_to_ride")
    eu = "ttr_europe:card:локомотив"
    us = "ttr_usa:card:локомотив"

    class Vectors:
        async def search_many(self, queries, allowed, limit):
            assert len(queries) == 2
            assert eu in allowed[0] and us not in allowed[0]
            assert us in allowed[1] and eu not in allowed[1]
            return [[eu], [us]]

    monkeypatch.setattr(db, "symbol_vectors", Vectors())
    scope = Scope(edition="ticket_to_ride")
    found = asyncio.run(db.find_components(["локомотив Европа", "локомотив США"], scope))
    assert {s.id for s in found[0]} >= {eu}
    assert {s.id for s in found[1]} >= {us}
    assert scope.edition == "ticket_to_ride"
    monkeypatch.setattr(db, "symbol_vectors", None)
    [only_eu] = asyncio.run(db.find_components(["локомотив США"], Scope(edition="ttr_europe")))
    assert us not in {s.id for s in only_eu}
