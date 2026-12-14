import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import get_args

import snowballstemmer
from rank_bm25 import BM25Okapi

from domain.entities.search import Chunk, Document, Evidence, Expansion, Scope, Symbol
from domain.repositories.chunk_repository import VectorSearch

_STEMMER = snowballstemmer.stemmer("russian")
_STOP_WORDS = (
    "а и в во на под над я у к с со от о об до из за по для или если как какой какая какие "
    "что ли можно мы это этот эта то тут мой меня могу мне бы же его он она"
)
_STOP = set(_STOP_WORDS.split())


@lru_cache(maxsize=16384)
def _stem(word: str) -> str:
    return _STEMMER.stemWord(word)


def tokens(text: str) -> list[str]:
    words = re.findall(r"[а-яa-z0-9]+", text.lower().replace("ё", "е"))
    return [_stem(w) for w in words if w not in _STOP]


class KeywordIndex:
    def __init__(self, rows: dict[str, tuple[str, str]]):
        self.ids = list(rows)
        self.names = [tokens(name) for name, _ in rows.values()]
        self.bm25 = BM25Okapi([tokens(name + " " + body) for name, body in rows.values()])

    def search(self, query: str, allowed: set[str], limit: int) -> list[str]:
        terms = tokens(query)
        if not terms:
            return []
        scores = self.bm25.get_scores(terms)
        matches = []
        for key, name, score in zip(self.ids, self.names, scores):
            if key not in allowed or score <= 0:
                continue
            # Полное название ячейки или символа важнее случайного упоминания.
            if name == terms:
                score += 20
            matches.append((key, score))
        return [key for key, _ in sorted(matches, key=lambda x: -x[1])[:limit]]


class Retriever:
    def __init__(self, folder: Path, vectors: VectorSearch | None = None):
        self.vectors = vectors
        docs = [
            Document.model_validate(x) for x in json.loads((folder / "documents.json").read_text())
        ]
        self.documents = {doc.id: doc for doc in docs}
        chunks = [
            Chunk.model_validate_json(line)
            for line in (folder / "chunks.jsonl").read_bytes().splitlines()
        ]
        self.chunks = {c.id: c for c in chunks}
        entries = json.loads((folder / "symbols.json").read_text())
        self.symbols = [Symbol.model_validate(x) for x in entries]
        self.rules_index = KeywordIndex({c.id: (c.title, c.search_text) for c in chunks})
        self.symbol_index = KeywordIndex(
            {s.id: (s.name, f"{s.name} {s.appearance} {s.meaning}") for s in self.symbols}
        )

    def allowed(self, scope: Scope) -> set[str]:
        excluded = (
            set(get_args(Expansion)) - set(scope.expansions or ())
            if scope.expansions is not None
            else set()
        )
        allowed = {
            c.id
            for c in self.chunks.values()
            if scope.edition in c.editions
            and c.document_id not in excluded
            and (not scope.players or not c.players or scope.players in c.players)
        }
        return {
            key
            for key in allowed
            if not self.chunks[key].corrects or allowed.intersection(self.chunks[key].corrects)
        }

    def evidence(self, ids: list[str], allowed: set[str]) -> list[Evidence]:
        found = {}
        for key in ids:
            if key not in allowed:
                continue
            c = self.chunks[key]
            for linked in (c.id, c.correction_id, *c.related_ids):
                if linked in allowed and linked not in found:
                    rule = self.chunks[linked]
                    found[linked] = Evidence(
                        citation_id=rule.id,
                        document_id=rule.document_id,
                        document=self.documents[rule.document_id].title,
                        page=rule.page,
                        title=rule.title,
                        text=rule.text,
                        correction_id=rule.correction_id,
                    )
        return list(found.values())

    async def rules(self, query: str, scope: Scope, limit: int = 5) -> list[Evidence]:
        allowed = self.allowed(scope)
        keys = self.rules_index.search(query, allowed, limit * 4)
        if self.vectors:
            semantic = await self.vectors.search(query, allowed, limit * 4)
            scores = Counter()
            for ranking in (keys, semantic):
                for rank, key in enumerate(ranking, 1):
                    scores[key] += 1 / (10 + rank)
            keys = [key for key, _ in scores.most_common(limit)]
        return self.evidence(keys[:limit], allowed)

    def icon_guide(self, scope: Scope) -> dict[str, str]:
        allowed = self.allowed(scope)
        return {
            symbol.name: symbol.appearance
            for symbol in self.symbols
            if symbol.kind == "icon" and allowed.intersection(symbol.source_ids)
        }

    def components(self, query: str, scope: Scope, limit: int = 4) -> list[Symbol]:
        allowed = self.allowed(scope)
        candidates = {}
        for symbol in self.symbols:
            ids = [key for key in symbol.source_ids if key in allowed]
            if ids:
                candidates[symbol.id] = symbol.model_copy(update={"source_ids": ids})
        # Два термина в справочниках «Восстания» и «Бессмертия» относятся к одному значку.
        query = re.sub(
            r"удал\w* (?:карт\w* )?интриг\w*", "сброс карты интриги", query, flags=re.IGNORECASE
        )
        return [candidates[key] for key in self.symbol_index.search(query, set(candidates), limit)]

    def page(self, document_id: str, page: int, scope: Scope) -> list[Evidence]:
        doc = self.documents.get(document_id)
        if not doc or not 1 <= page <= doc.pages:
            raise ValueError("Неизвестный документ или страница")
        chunks = sorted(
            (c for c in self.chunks.values() if c.document_id == document_id and c.page == page),
            key=lambda c: c.order,
        )
        return self.evidence([c.id for c in chunks], self.allowed(scope))

    def by_ids(self, ids: list[str], scope: Scope) -> list[Evidence]:
        return self.evidence(ids, self.allowed(scope))
