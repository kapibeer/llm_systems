from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Scope(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    # Если версия пока неизвестна, используем идентификатор семейства.
    edition: str
    # None — состав дополнений неизвестен, () — игра без дополнений.
    expansions: tuple[str, ...] | None = None
    players: Literal[1, 2, 3, 4, 5, 6] | None = None
    only_addon: str | None = None

    @model_validator(mode="after")
    def compatible(self):
        from domain.catalog import expansions

        if set(self.expansions or ()) - expansions(self.edition).keys():
            raise ValueError("Дополнение не относится к выбранной игре")
        if self.only_addon and self.expansions != (self.only_addon,):
            raise ValueError("Нужно выбрать одно дополнение")
        return self


class Document(BaseModel):
    id: str
    title: str
    file: str
    pages: int


class Chunk(BaseModel):
    id: str
    kind: str = "rule"
    document_id: str
    page: int
    order: int
    editions: list[str]
    players: list[int]
    title: str
    text: str
    search_text: str
    correction_id: str | None = None
    corrects: list[str] = Field(default_factory=list)
    related_ids: list[str] = Field(default_factory=list)

    @field_validator("editions")
    @classmethod
    def known_editions(cls, values):
        from domain.catalog import EDITIONS

        if not values or set(values) - EDITIONS.keys():
            raise ValueError("Неизвестная редакция в правилах")
        return values


class Symbol(BaseModel):
    id: str
    name: str
    kind: str
    appearance: str
    meaning: str
    source_ids: list[str]

    @property
    def search_text(self) -> str:
        return f"{self.name}. {self.appearance} {self.meaning}"


class Evidence(BaseModel):
    citation_id: str
    document_id: str
    document: str
    page: int
    title: str
    text: str
    correction_id: str | None = None
    editions: list[str] | None = None


class SearchResult(BaseModel):
    rules: list[Evidence] = Field(default_factory=list)
    symbols: list[Symbol] = Field(default_factory=list)
