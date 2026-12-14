import os
import re
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, SecretStr

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "dune"
LOCAL = ROOT / ".local"


class Settings(BaseModel):
    api_key: SecretStr
    chat_model: str = "qwen/qwen3.8-flash"
    embedding_model: str = "qwen/qwen3-embedding-4b"

    @classmethod
    def load(cls):
        load_dotenv(ROOT / ".env", interpolate=False)
        key = os.getenv("POLZA_API_KEY", "").strip()
        key = re.sub(r"^Bearer\s+", "", key, flags=re.IGNORECASE).strip()
        if not key:
            raise ValueError("Укажи POLZA_API_KEY в project/.env")
        return cls(
            api_key=key,
            **{
                field: os.environ[var]
                for field, var in (
                    ("chat_model", "POLZA_CHAT_MODEL"),
                    ("embedding_model", "POLZA_EMBEDDING_MODEL"),
                )
                if os.getenv(var)
            },
        )
