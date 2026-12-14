import asyncio

import pytest

from domain.entities.search import Scope
from infrastructure.config.settings import DATA, ROOT
from infrastructure.db.qdrant.chunk_repository import QdrantChunkRepository
from infrastructure.rag.retriever import Retriever
from usecases.search import SearchUseCase


@pytest.fixture(scope="module")
def db():
    return Retriever(DATA)


def test_dune_integrity(db):
    assert (len(db.documents), len(db.chunks), len(db.symbols)) == (11, 538, 199)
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
    [symbol] = db.components("Научная станция", scope)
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
    index = QdrantChunkRepository(tmp_path, Embeddings(), "test", {k: db.chunks[k] for k in keys})
    try:
        assert asyncio.run(index.build(batch_size=1)) == 2
        assert asyncio.run(index.build()) == 0
        assert asyncio.run(index.search("Восстание", {keys[0]}, 2)) == keys[:1]
    finally:
        index.close()
