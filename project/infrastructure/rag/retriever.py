import asyncio
import itertools
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import snowballstemmer
from rank_bm25 import BM25Okapi

from domain.catalog import ADDONS, CATALOG, EDITIONS, editions_for, resolve_edition
from domain.entities.errors import ProviderError
from domain.entities.search import Chunk, Document, Evidence, Scope, Symbol
from domain.repositories.chunk_repository import BatchVectorSearch, VectorSearch
from infrastructure.telemetry import span

VECTOR_TIMEOUT = 4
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


def reciprocal_ranks(*rankings: list[str]) -> list[str]:
    scores = Counter()
    for ranking in rankings:
        for rank, key in enumerate(ranking, 1):
            scores[key] += 1 / (10 + rank)
    return [key for key, _ in scores.most_common()]


class Retriever:
    def __init__(self, folder: Path, vectors: VectorSearch | None = None):
        self.vectors = vectors
        self.symbol_vectors: BatchVectorSearch | None = None
        docs = [
            Document.model_validate(x) for x in json.loads((folder / "documents.json").read_text())
        ]
        self.documents = {doc.id: doc for doc in docs}
        chunks = [
            Chunk.model_validate_json(line)
            for line in (folder / "chunks.jsonl").read_bytes().splitlines()
        ]
        self.chunks = {c.id: c for c in chunks}
        self.neighbors: dict[str, list[str]] = {c.id: [] for c in chunks}
        ordered = sorted(chunks, key=lambda c: (c.document_id, c.page, c.order))
        for left, right in itertools.pairwise(ordered):
            if left.document_id != right.document_id:
                continue
            if left.page == right.page or left.title == right.title:
                self.neighbors[left.id].append(right.id)
                self.neighbors[right.id].append(left.id)
        entries = json.loads((folder / "symbols.json").read_text())
        self.symbols = [Symbol.model_validate(x) for x in entries]
        if len({s.id for s in self.symbols}) != len(self.symbols):
            raise ValueError(f"Повторяющийся ID компонента в {folder.name}")
        for symbol in self.symbols:
            if not symbol.source_ids or not self.chunks.keys() >= set(symbol.source_ids):
                raise ValueError(f"Неизвестный источник компонента {symbol.id}")
        # Картинки держим отдельно от текстовой выдачи, которая попадает в трейс.
        self.symbol_images = {
            entry["id"]: entry["image"]
            for entry in entries
            if (entry.get("image") or "").startswith("data:image/webp;base64,")
        }
        self.rules_index = KeywordIndex({c.id: (c.title, c.search_text) for c in chunks})
        self.aliases = {
            tuple(tokens(alias)): name
            for alias, name in CATALOG.get(folder.name, {}).get("symbol_aliases", {}).items()
        }
        self.symbol_index = KeywordIndex(
            {s.id: (s.name, f"{s.name} {s.appearance} {s.meaning}") for s in self.symbols}
        )

    def allowed(self, scope: Scope) -> set[str]:
        editions = editions_for(scope.edition)
        excluded = (
            ADDONS.keys() - set(scope.expansions or ()) if scope.expansions is not None else set()
        )
        allowed = {
            c.id
            for c in self.chunks.values()
            if not editions.isdisjoint(c.editions)
            and (not scope.only_addon or c.document_id == scope.only_addon)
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
                        editions=rule.editions,
                    )
        return list(found.values())

    def _component_sources(self, query: str, scope: Scope) -> list[str]:
        """Одно название может встречаться у разных игровых объектов."""
        terms = set(tokens(query))
        matches = self.components(query, scope)
        names = {frozenset(tokens(s.name)) for s in matches}
        matched = {name for name in names if name and name <= terms}
        if len(matched) != 1:
            return []
        name = matched.pop()
        sources = {}
        for item in matches:
            if name <= set(tokens(f"{item.name} {item.appearance} {item.meaning}")):
                sources.update(dict.fromkeys(item.source_ids))
        # Правила применения важнее перечня деталей в коробке.
        return sorted(
            (key for key in sources if self.chunks[key].kind != "inventory"),
            key=lambda key: self.chunks[key].kind != "rule",
        )

    def _example_for(self, rule: Chunk, allowed: set[str]) -> str | None:
        # Пример на той же странице должен касаться того же предмета правила.
        subject = set(tokens(rule.title))
        for item in self.chunks.values():
            if (
                item.kind == "example"
                and item.id in allowed
                and item.document_id == rule.document_id
                and item.page == rule.page
                and subject.intersection(tokens(item.title))
            ):
                return item.id
        return None

    def component_by_description(self, query: str, scope: Scope) -> list[Evidence]:
        """Перепроверяем совпадение по описанию в именованных разделах правил."""
        best = self.components(query, scope, limit=2)
        if not best:
            return []
        symbol = best[0]
        terms = set(tokens(query))
        allowed = self.allowed(scope)
        matches = [
            item.id
            for item in self.chunks.values()
            if item.id in allowed
            and item.title.casefold() == symbol.name.casefold()
            and len(terms.intersection(tokens(item.text))) >= 2
        ]
        if len(matches) > 1:
            return self.evidence(matches[:5], allowed)
        # У одиночного совпадения дополнительно сверяем название и источник.
        # Учитываем разные окончания в заголовке правила и в справочнике.
        candidates = dict.fromkeys(matches + self.rules_index.search(query, allowed, 5))
        confirmed = [
            key
            for key in candidates
            if self.chunks[key].kind == "rule"
            and len(terms.intersection(tokens(self.chunks[key].text))) >= 3
            and any(
                key in entry.source_ids
                and self.chunks[key].title.casefold().startswith(entry.name.casefold())
                for entry in best
            )
        ]
        return self.evidence(confirmed, allowed)

    def component_rules(self, query: str, scope: Scope) -> list[Evidence]:
        allowed = self.allowed(scope)
        related = self._component_sources(query, scope)
        if not related:
            return []
        terms = set(tokens(query))

        # У совпадений по названию проверяем ещё и слова из описания ситуации.
        def coverage(key):
            c = self.chunks[key]
            return len(terms.intersection(tokens(c.title + " " + c.text)))

        scores = {key: coverage(key) for key in related}
        best = max(scores.values())
        if best < 2:
            return []
        titles = {self.chunks[k].title.casefold() for k in related if scores[k] == best}
        # Одноимённые компоненты из разных редакций сравниваем вместе.
        ids = [key for key in related if self.chunks[key].title.casefold() in titles]
        if len(ids) > 5:
            return []
        for key in ids.copy():
            rule = self.chunks[key]
            if example := self._example_for(rule, allowed):
                ids.append(example)
            for item in self.chunks.values():
                if (
                    item.id in allowed
                    and item.document_id == rule.document_id
                    and item.page == rule.page
                    and item.kind == "rule"
                    and terms.intersection(tokens(item.title))
                ):
                    ids.append(item.id)
        return self.evidence(list(dict.fromkeys(ids))[:5], allowed)

    def supporting_rules(self, query: str, scope: Scope, primary: list[str]) -> list[Evidence]:
        """Дополняем выдержку связанными условиями и вариантами из других редакций."""
        allowed = self.allowed(scope)
        terms = set(tokens(query))
        if not terms:
            return []
        titles = {self.chunks[k].title.casefold() for k in primary if k in allowed}
        linked = self._component_sources(query, scope)
        ranked = self.rules_index.search(query, allowed, 12)
        top_sources = {
            key
            for symbol in self.components(query, scope, limit=1)
            for key in symbol.source_ids
            if key in allowed and key in ranked
        }
        candidates = dict.fromkeys(linked + ranked)
        # Определение термина из найденного правила может не повторять вопрос.
        pages = {(self.chunks[k].document_id, self.chunks[k].page) for k in primary if k in allowed}
        definitions = {
            term for k in primary if k in allowed for term in tokens(self.chunks[k].text)
        }
        # В FAQ условие часто сформулировано как вопрос игрока.
        for k, item in self.chunks.items():
            if k not in allowed:
                continue
            if (
                item.title.casefold() in titles
                or item.kind == "faq"
                or (item.document_id, item.page) in pages
            ):
                candidates[k] = None
        quotes = [
            s.lower().replace("ё", "е") for s in re.findall(r'[«“"]([^»”"]{10,})[»”"]', query)
        ]

        def score(key):
            item = self.chunks[key]
            title = set(tokens(item.title))
            body = set(tokens(item.text))
            match = len(terms & title)
            phrase = any(q in item.text.lower().replace("ё", "е") for q in quotes)
            headline = tokens(item.text.split("?", 1)[0]) if item.kind == "faq" else []
            pair = any(
                a in terms and b in terms and a != b for a, b in itertools.pairwise(headline)
            )
            related = (
                (item.document_id, item.page) in pages
                and item.kind == "rule"
                and bool(title & definitions)
                and len(terms & body) >= 2
            )
            return (
                20 * phrase
                + 5 * pair
                + 3 * related
                + 5 * (key in top_sources)
                + 4 * (item.title.casefold() in titles)
                + 2 * (key in linked)
                + 2 * match
                + min(8, len(body & terms))
                - 2 * (item.kind == "example")
                - 2 * (item.kind == "space")
            )

        scores = {
            k: score(k)
            for k in candidates
            if k not in primary and self.chunks[k].kind != "inventory"
        }
        choices = sorted(scores, key=scores.get, reverse=True)
        return self.evidence([k for k in choices if scores[k] >= 6][:5], allowed)

    def _with_neighbors(self, hits: list[Evidence], allowed: set[str]) -> list[Evidence]:
        """Добавляем контекст двух первых совпадений, сохраняя порядок и ссылки."""
        seen = {hit.citation_id for hit in hits}
        extra = []
        for hit in hits[:2]:
            for key in self.neighbors[hit.citation_id]:
                if key in seen or key not in allowed:
                    continue
                for item in self.evidence([key], allowed):
                    if item.citation_id not in seen:
                        seen.add(item.citation_id)
                        extra.append(item)
        return [*hits, *extra]

    async def rules(self, query: str, scope: Scope, limit: int = 5) -> list[Evidence]:
        allowed = self.allowed(scope)
        keys = self.rules_index.search(query, allowed, limit * 4)
        if self.vectors:
            with span("retrieval.vector") as operation:
                try:
                    async with asyncio.timeout(VECTOR_TIMEOUT):
                        semantic = await self.vectors.search(query, allowed, limit * 4)
                except (TimeoutError, ProviderError) as exc:
                    if not keys or (isinstance(exc, ProviderError) and not exc.retryable):
                        raise
                    # Локальные совпадения уже отфильтрованы по редакции и дополнениям.
                    operation.set_attribute("fallback", "bm25")
                    operation.set_attribute(
                        "reason", str(exc) if isinstance(exc, ProviderError) else "timeout"
                    )
                else:
                    keys = reciprocal_ranks(keys, semantic)
        hits = self.evidence(keys[:limit], allowed)
        return self._with_neighbors(hits, allowed) if limit > 1 else hits

    def _candidates(self, scope: Scope) -> dict[str, Symbol]:
        allowed = self.allowed(scope)
        candidates = {}
        for symbol in self.symbols:
            ids = [key for key in symbol.source_ids if key in allowed]
            if ids:
                candidates[symbol.id] = symbol.model_copy(update={"source_ids": ids})
        return candidates

    def icon_guide(self, scope: Scope) -> dict[str, str]:
        # В старых трейсах модели показывали только иллюстрированную часть справочника.
        return {
            s.name: s.appearance
            for s in self._candidates(scope).values()
            if s.id in self.symbol_images
        }

    def components(self, query: str, scope: Scope, limit: int = 4) -> list[Symbol]:
        candidates = self._candidates(scope)
        query = self.aliases.get(tuple(tokens(query)), query)
        return [candidates[key] for key in self.symbol_index.search(query, set(candidates), limit)]

    async def find_components(
        self, queries: list[str], scope: Scope, limit: int = 4
    ) -> list[list[Symbol]]:
        """Одно обращение за эмбеддингами для всех описаний в вызове инструмента."""
        # Упоминание версии в одном описании не меняет сессию и соседние запросы.
        scopes = [
            scope if scope.edition in EDITIONS else resolve_edition(scope, q) for q in queries
        ]
        by_scope = {s: self._candidates(s) for s in dict.fromkeys(scopes)}
        candidates = [by_scope[s] for s in scopes]
        names = [self.aliases.get(tuple(tokens(q)), q) for q in queries]
        rankings = []
        pending = []
        for i, query in enumerate(names):
            terms = tokens(query)
            choices = candidates[i]
            exact = [key for key, s in choices.items() if tokens(s.name) == terms]
            if exact:
                rankings.append(exact)
            else:
                rankings.append(self.symbol_index.search(query, set(choices), limit * 4))
                if terms and choices:
                    pending.append(i)
        if self.symbol_vectors and pending:
            with span("retrieval.symbols.vector") as operation:
                try:
                    async with asyncio.timeout(VECTOR_TIMEOUT):
                        hits = await self.symbol_vectors.search_many(
                            [names[i] for i in pending],
                            [set(candidates[i]) for i in pending],
                            limit * 4,
                        )
                except (TimeoutError, ProviderError) as exc:
                    if not all(rankings[i] for i in pending) or (
                        isinstance(exc, ProviderError) and not exc.retryable
                    ):
                        raise
                    operation.set_attribute("fallback", "bm25")
                    operation.set_attribute(
                        "reason", str(exc) if isinstance(exc, ProviderError) else "timeout"
                    )
                else:
                    for i, semantic in zip(pending, hits, strict=True):
                        rankings[i] = reciprocal_ranks(rankings[i], semantic)
        return [[candidates[i][k] for k in keys[:limit]] for i, keys in enumerate(rankings)]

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
