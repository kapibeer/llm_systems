import os
import re
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, SecretStr

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
LOCAL = ROOT / ".local"
OPENAI_EMBEDDINGS = {"text-embedding-3-small", "text-embedding-3-large"}
LEGACY_EMBEDDING = "qwen/qwen3-embedding-4b"
DEFAULT_EMBEDDING = "text-embedding-3-large"
DEFAULT_CHAT_MODEL = "gpt-5.4"


def _key(name: str) -> SecretStr:
    value = re.sub(r"^Bearer\s+", "", os.getenv(name, "").strip(), flags=re.IGNORECASE).strip()
    if not value:
        raise ValueError(f"Укажи {name} в project/.env")
    return SecretStr(value)


class Settings(BaseModel):
    openai_api_key: SecretStr | None = None
    polza_api_key: SecretStr | None = None
    chat_model: str = DEFAULT_CHAT_MODEL
    reasoning_effort: Literal["none", "low"] = "low"
    embedding_model: str = DEFAULT_EMBEDDING

    @classmethod
    def load(cls, *, chat=True, embeddings=False):
        load_dotenv(ROOT / ".env", interpolate=False)
        model = os.getenv("EMBEDDING_MODEL", "").strip() or DEFAULT_EMBEDDING
        if embeddings and model not in OPENAI_EMBEDDINGS and model != LEGACY_EMBEDDING:
            raise ValueError("Неизвестная модель EMBEDDING_MODEL")
        use_openai = chat or (embeddings and model in OPENAI_EMBEDDINGS)
        return cls(
            openai_api_key=_key("OPENAI_API_KEY") if use_openai else None,
            polza_api_key=_key("POLZA_API_KEY")
            if embeddings and model == LEGACY_EMBEDDING
            else None,
            embedding_model=model,
            chat_model=os.getenv("OPENAI_CHAT_MODEL", "").strip() or DEFAULT_CHAT_MODEL,
        )
