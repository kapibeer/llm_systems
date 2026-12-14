from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from domain.entities.search import Evidence, Scope, SearchResult, Symbol


class SearchBackend(Protocol):
    def icon_guide(self, scope: Scope) -> dict[str, str]: ...
    async def rules(self, query: str, scope: Scope) -> list[Evidence]: ...
    def components(self, query: str, scope: Scope) -> list[Symbol]: ...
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
        "Найти до 5 фрагментов правил по русскому запросу. Возвращает также официальные исправления.",
    ),
    "search_symbols": (
        Search,
        "Найти значки, жетоны или ячейки по названию или внешнему виду. Один или до 5 разных описаний через |. Вернёт совпадения и правила для лучших совпадений.",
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
            for query in queries:
                matches = self.backend.components(query, self.scope)
                for symbol in matches[: 2 if len(queries) > 1 else 4]:
                    symbols[symbol.id] = symbol
                    self.related.update(symbol.source_ids)
                if matches:
                    references.update(dict.fromkeys(matches[0].source_ids))
            rules = self.backend.by_ids(list(references)[:10], self.scope)
            self.seen.update((rule.citation_id, rule) for rule in rules)
            return SearchResult(symbols=list(symbols.values()), rules=rules)
        if name == "search_rules":
            rules = await self.backend.rules(args.query, self.scope)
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
