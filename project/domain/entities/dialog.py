from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from domain.entities.search import Scope


class CatalogExamples(list):
    """Optional model content: one heading followed by pairs of ID and image."""


@dataclass(frozen=True)
class Question:
    text: str
    scope: Scope | None
    history: str = ""
    photo: bytes | None = field(default=None, repr=False)
    unsupported_edition: str | None = None

    game: str = ""
    edition: str = ""
    context_photo: bytes | None = field(default=None, repr=False)

    def __post_init__(self):
        if (not self.text.strip() and not self.photo) or len(self.text) > 2000:
            raise ValueError("Нужен вопрос до 2 000 символов или фото")
        for data in (self.photo, self.context_photo):
            if data is not None and (len(data) > 10 * 1024**2 or not self._mime(data)):
                raise ValueError("Поддерживается фото JPEG или PNG до 10 МБ")

    @property
    def image_type(self):
        return self._mime(self.photo)

    @staticmethod
    def _mime(data):
        if data and data.startswith(b"\xff\xd8\xff"):
            return "image/jpeg"
        if data and data.startswith(b"\x89PNG\r\n\x1a\n"):
            return "image/png"
        return None


class PhotoReading(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    action: Literal["inspect", "clarify", "refuse"]
    kind: Literal["card", "board", "symbol", "other"] = "other"
    targets: list[str] = Field(default_factory=list, max_length=30)
    selected: bool = False
    object: str = Field(default="", max_length=250)
    text: str = Field(min_length=1, max_length=2000)
    symbols: list[str] = Field(default_factory=list, max_length=20)


EVIDENCE_GAPS = {
    "rule_missing": "Модель не нашла подходящего правила.",
    "condition_missing": "По оценке модели, найденное правило не описывает нужное условие.",
    "edition_missing": "Модель не нашла правил нужной версии или дополнения.",
    "conflict": "Модель обнаружила расхождение в правилах одной версии.",
}


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    action: Literal["answer", "clarify", "refuse"]
    text: str = Field(min_length=1, max_length=1800)
    citation_ids: list[str] = Field(default_factory=list, max_length=12)
    component_ids: list[str] = Field(default_factory=list, max_length=12)


@dataclass
class Reply:
    action: Literal["answer", "clarify", "refuse", "error"]
    text: str
    citations: list[dict] = field(default_factory=list)
    component_ids: list[str] = field(default_factory=list)
    reason: str | None = None
    trace: list[dict] = field(default_factory=list)
