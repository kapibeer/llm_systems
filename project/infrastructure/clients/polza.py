from dataclasses import dataclass
from math import isfinite
from time import perf_counter

import httpx

from domain.entities.errors import ProviderError
from infrastructure.config.settings import Settings


@dataclass
class Call:
    kind: str
    ms: int
    status: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_rub: float | None = None


class PolzaClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.calls: list[Call] = []
        self.http = httpx.AsyncClient(
            base_url="https://polza.ai/api/v1/",
            headers={"Authorization": f"Bearer {settings.api_key.get_secret_value()}"},
            timeout=25,
        )

    async def close(self):
        await self.http.aclose()

    async def _post(self, path: str, body: dict) -> dict:
        start = perf_counter()
        call = Call(path, 0, "interrupted")
        self.calls.append(call)
        try:
            response = await self.http.post(path, json=body)
            if not response.is_success:
                code = response.status_code
                call.status = f"http_{code}"
                raise ProviderError(call.status, code in (408, 429) or code >= 500)
            result = response.json()
            if not isinstance(result, dict) or result.get("error"):
                call.status = "invalid_response"
                raise ProviderError(call.status)
            usage = result.get("usage") or {}
            call.input_tokens = usage.get("prompt_tokens", usage.get("total_tokens"))
            call.output_tokens = usage.get("completion_tokens")
            cost = usage.get("cost_rub", usage.get("cost"))
            call.cost_rub = float(cost) if cost is not None else None
            call.status = "ok"
            return result
        except httpx.RequestError as exc:
            call.status = type(exc).__name__
            raise ProviderError(call.status, True) from None
        except (ValueError, TypeError, AttributeError):
            call.status = "invalid_response"
            raise ProviderError(call.status) from None
        finally:
            call.ms = round((perf_counter() - start) * 1000)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        data = await self._post(
            "embeddings",
            {
                "model": self.settings.embedding_model,
                "input": texts if len(texts) > 1 else texts[0],
                "encoding_format": "float",
            },
        )
        try:
            items = sorted(data["data"], key=lambda item: item["index"])
            if [x["index"] for x in items] != list(range(len(texts))):
                raise ValueError
            vectors = [item["embedding"] for item in items]
            if any(
                not v or len(v) != len(vectors[0]) or not all(map(isfinite, v)) for v in vectors
            ):
                raise ValueError
            return vectors
        except (KeyError, ValueError, TypeError):
            raise ProviderError("invalid_embeddings") from None

    async def chat(self, messages: list[dict], tools: list[dict]) -> dict:
        data = await self._post(
            "chat/completions",
            {
                "model": self.settings.chat_model,
                "messages": messages,
                **({"tools": tools} if tools else {"response_format": {"type": "json_object"}}),
                "temperature": 0,
                "max_tokens": 900,
                "stream": False,
                "reasoning": {"effort": "none"},
            },
        )
        try:
            message = data["choices"][0]["message"]
            if not isinstance(message, dict):
                raise TypeError
            return message
        except (ValueError, IndexError, KeyError, TypeError):
            raise ProviderError("invalid_completion") from None
