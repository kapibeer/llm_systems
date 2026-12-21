import json
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from domain.catalog import EDITIONS
from domain.entities.search import Document, Evidence, Scope, SearchResult, Symbol


def grouped_output(result: SearchResult) -> str:
    """Один блок на PDF. Общие правила нескольких редакций показываем один раз."""
    documents = {}
    sections = {}
    for rule in result.rules:
        doc = documents.setdefault(
            rule.document_id,
            {"document_id": rule.document_id, "document": rule.document, "sections": []},
        )
        editions = tuple(sorted(rule.editions or ()))
        key = (rule.document_id, editions)
        if key not in sections:
            sections[key] = []
            doc["sections"].append(
                {
                    "editions": {code: EDITIONS[code][1] for code in editions},
                    "rules": sections[key],
                }
            )
        sections[key].append(
            rule.model_dump(exclude={"document_id", "document", "editions"}, exclude_none=True)
        )
    return json.dumps(
        {
            "documents": list(documents.values()),
            "symbols": [s.model_dump() for s in result.symbols],
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def compact_output(payload: str, shown: set[str]) -> str:
    """Replace repeated search hits by their IDs, retaining order and document scope."""
    result = json.loads(payload)
    changed = False
    for doc in result.get("documents", []):
        for section in doc["sections"]:
            for index, rule in enumerate(section["rules"]):
                key = rule["citation_id"]
                if key in shown:
                    section["rules"][index] = {"citation_id": key, "already_shown": True}
                    changed = True
                shown.add(key)
    if not changed:
        return payload
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))


class SearchBackend(Protocol):
    documents: dict[str, Document]
    symbol_images: dict[str, str]

    def component_rules(self, query: str, scope: Scope) -> list[Evidence]: ...
    def component_by_description(self, query: str, scope: Scope) -> list[Evidence]: ...
    def supporting_rules(self, query: str, scope: Scope, primary: list[str]) -> list[Evidence]: ...
    def icon_guide(self, scope: Scope) -> dict[str, str]: ...
    async def rules(self, query: str, scope: Scope) -> list[Evidence]: ...
    def components(self, query: str, scope: Scope) -> list[Symbol]: ...
    async def find_components(self, queries: list[str], scope: Scope) -> list[list[Symbol]]: ...
    def page(self, document_id: str, page: int, scope: Scope) -> list[Evidence]: ...
    def by_ids(self, ids: list[str], scope: Scope) -> list[Evidence]: ...


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)


class Search(Arguments):
    query: str = Field(min_length=1, max_length=350)


class Page(Arguments):
    document_id: str = Field(pattern=r"^[a-z_]{1,40}$")
    page: int = Field(ge=1, le=100)


class Fragments(Arguments):
    ids: list[str] = Field(min_length=1, max_length=6)


TOOLS = {
    "search_rules": (
        Search,
        "Поиск по правилам. До 5 совпадений, определения компонентов, пояснения и исправления.",
    ),
    "search_symbols": (
        Search,
        "Поиск компонентов по названию или внешнему виду. Используйте русские названия и описания, до 5 запросов через |. Вернёт ID, описания и связанные правила.",
    ),
    "read_rules": (Fragments, "Прочитать до 6 фрагментов по ID из предыдущих результатов."),
    "read_page": (Page, "Прочитать страницу найденного документа в порядке разделов."),
}
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": args.model_json_schema(),
        },
    }
    for name, (args, description) in TOOLS.items()
]


class SearchUseCase:
    def __init__(self, backend: SearchBackend, scope: Scope):
        self.backend = backend
        self.scope = scope
        self.seen: dict[str, Evidence] = {}
        self.related: set[str] = set()
        self._queries: dict[str, list[Evidence]] = {}

    async def _rules(self, query: str) -> list[Evidence]:
        """Достаём определения и исключения только по запросу самого агента."""
        hits = await self.backend.rules(query, self.scope)
        definitions = self.backend.component_rules(query, self.scope) or (
            self.backend.component_by_description(query, self.scope)
        )
        if not definitions:
            return hits
        extra = self.backend.supporting_rules(
            query, self.scope, [rule.citation_id for rule in definitions]
        )
        return list({r.citation_id: r for r in [*hits, *definitions, *extra]}.values())

    def symbol_sources(self, names: list[str]) -> list[str]:
        """Для распознанных значков оставляем прямое определение из прочитанных правил."""
        sources = []
        for name in dict.fromkeys(names):
            symbol = next(
                (
                    candidate
                    for candidate in self.backend.components(name, self.scope)
                    if candidate.name.casefold() == name.casefold()
                ),
                None,
            )
            if not symbol:
                continue
            options = [
                self.seen[key]
                for key in symbol.source_ids
                if key in self.seen and self.seen[key].title.casefold() == name.casefold()
            ]
            if options:
                # В одной редакции полное определение полезнее короткой памятки.
                best = max(
                    options,
                    key=lambda rule: (rule.document_id == self.scope.edition, len(rule.text)),
                )
                sources.append(best.citation_id)
        return sources

    async def run(self, name: str, arguments: str) -> SearchResult:
        if name not in TOOLS:
            raise ValueError("Неизвестный инструмент")
        args = TOOLS[name][0].model_validate_json(arguments)
        if name == "search_symbols":
            queries = [q.strip() for q in args.query.split("|") if q.strip()]
            if not 1 <= len(queries) <= 5:
                raise ValueError("Нужно от 1 до 5 описаний")
            symbols = {}
            references = {}
            related = {}
            for matches in await self.backend.find_components(queries, self.scope):
                for symbol in matches[: 2 if len(queries) > 1 else 4]:
                    if symbol.id in symbols:
                        ids = symbols[symbol.id].source_ids + symbol.source_ids
                        symbol = symbol.model_copy(update={"source_ids": list(dict.fromkeys(ids))})
                    symbols[symbol.id] = symbol
                    self.related.update(symbol.source_ids)
                    related.update(dict.fromkeys(symbol.source_ids))
                if matches:
                    references.update(dict.fromkeys(matches[0].source_ids))
            references.update(related)
            rules = self.backend.by_ids(list(references)[:10], self.scope)
            self.seen.update((rule.citation_id, rule) for rule in rules)
            return SearchResult(symbols=list(symbols.values()), rules=rules)
        if name == "search_rules":
            key = " ".join(args.query.casefold().split())
            if key not in self._queries:
                self._queries[key] = await self._rules(args.query)
            rules = self._queries[key]
        elif name == "read_page":
            if not any(r.document_id == args.document_id for r in self.seen.values()):
                raise ValueError("Сначала найдите документ")
            rules = self.backend.page(args.document_id, args.page, self.scope)
        else:
            if not set(args.ids).issubset(self.related | self.seen.keys()):
                raise ValueError("Сначала найдите фрагменты")
            rules = self.backend.by_ids(args.ids, self.scope)
        self.seen.update((rule.citation_id, rule) for rule in rules)
        return SearchResult(rules=rules)
