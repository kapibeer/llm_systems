from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Edition = Literal["imperium", "uprising"]
Expansion = Literal["rise_of_ix", "immortality", "bloodlines"]


class Scope(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    edition: Edition
    # None — состав дополнений неизвестен, () — игра без дополнений.
    expansions: tuple[Expansion, ...] | None = None
    players: Literal[1, 2, 3, 4, 6] | None = None


class Document(BaseModel):
    id: str
    title: str
    file: str
    pages: int


class Chunk(BaseModel):
    id: str
    document_id: str
    page: int
    order: int
    editions: list[Edition]
    players: list[int]
    title: str
    text: str
    search_text: str
    correction_id: str | None = None
    corrects: list[str] = Field(default_factory=list)
    related_ids: list[str] = Field(default_factory=list)


class Symbol(BaseModel):
    id: str
    name: str
    kind: str
    appearance: str
    meaning: str
    source_ids: list[str]


class Evidence(BaseModel):
    citation_id: str
    document_id: str
    document: str
    page: int
    title: str
    text: str
    correction_id: str | None = None


class SearchResult(BaseModel):
    rules: list[Evidence] = Field(default_factory=list)
    symbols: list[Symbol] = Field(default_factory=list)
