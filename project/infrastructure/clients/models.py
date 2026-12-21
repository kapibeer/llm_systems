from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from math import isfinite
from time import perf_counter

import httpx

from domain.entities.dialog import CatalogExamples
from domain.entities.errors import ProviderError
from infrastructure.clients.context import check_context
from infrastructure.config.settings import LEGACY_EMBEDDING, OPENAI_EMBEDDINGS, Settings
from infrastructure.telemetry import span

# Стандартные тарифы OpenAI, $ за 1 млн токенов (вход, кэш, выход).
# https://developers.openai.com/api/docs/models/gpt-5.4-mini
# https://developers.openai.com/api/docs/models/gpt-5.4
RATES_USD = {
    "gpt-5.4-mini": (0.75, 0.075, 4.50),
    "gpt-5.4": (2.50, 0.25, 15.00),
    "gpt-5.4-nano": (0.20, 0.02, 1.25),
}
EMBEDDING_USD_PER_MILLION = {"text-embedding-3-large": 0.13, "text-embedding-3-small": 0.02}


@dataclass
class Call:
    kind: str
    ms: int
    status: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_rub: float | None = None
    model: str | None = None
    cost_usd: float | None = None
    cached_tokens: int | None = None
    reasoning_tokens: int | None = None


def openai_cost(call: Call) -> float | None:
    rates = RATES_USD.get(call.model)
    if not rates or call.input_tokens is None or call.output_tokens is None:
        return None
    cached = call.cached_tokens
    if type(cached) is not int or not 0 <= cached <= call.input_tokens:
        return None
    if call.model == "gpt-5.4" and call.input_tokens > 272_000:
        return None
    regular, discounted, output = rates
    return round(
        ((call.input_tokens - cached) * regular + cached * discounted + call.output_tokens * output)
        / 1_000_000,
        9,
    )


class ModelClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._calls = ContextVar("model_calls", default=None)
        self._outputs = ContextVar("response_items", default=None)
        self._default_calls: list[Call] = []
        self.http = httpx.AsyncClient(timeout=25)

    @property
    def calls(self):
        calls = self._calls.get()
        return calls if calls is not None else self._default_calls

    @contextmanager
    def request_calls(self):
        # У параллельных чатов независимые счётчики токенов и затрат.
        calls = []
        token = self._calls.set(calls)
        outputs = self._outputs.set({})
        try:
            yield calls
        finally:
            self._outputs.reset(outputs)
            self._calls.reset(token)

    async def close(self):
        await self.http.aclose()

    async def _post(self, path: str, body: dict) -> dict:
        if path in ("chat/completions", "responses"):
            check_context(body)
            provider, url, key = (
                "openai",
                f"https://api.openai.com/v1/{path}",
                self.settings.openai_api_key,
            )
        elif path == "embeddings" and body["model"] in OPENAI_EMBEDDINGS:
            provider, url, key = (
                "openai",
                "https://api.openai.com/v1/embeddings",
                self.settings.openai_api_key,
            )
        elif path == "embeddings" and body["model"] == LEGACY_EMBEDDING:
            provider, url, key = (
                "polza",
                "https://polza.ai/api/v1/embeddings",
                self.settings.polza_api_key,
            )
        else:
            raise ValueError("Неизвестный метод API")
        if not key:
            raise ProviderError(f"missing_{provider}_key")
        start = perf_counter()
        call = Call(path, 0, "interrupted", model=body["model"])
        if provider == "openai":
            call.cost_rub = 0.0
        else:
            call.cost_usd = 0.0
        self.calls.append(call)
        with span(provider + "." + path.split("/")[0], model=body["model"]) as api:
            try:
                return await self._send(url, key, body, call, start)
            finally:
                for key, value in vars(call).items():
                    if value is not None:
                        api.set_attribute(key, value)

    async def _send(self, url, key, body, call, start):
        try:
            response = await self.http.post(
                url, json=body, headers={"Authorization": f"Bearer {key.get_secret_value()}"}
            )
            if not response.is_success:
                code = response.status_code
                call.status = f"http_{code}"
                if code == 400 and b"context_length_exceeded" in response.content:
                    call.status = "context_limit"
                    raise ProviderError(call.status)
                if code == 429 and b"insufficient_quota" in response.content:
                    call.status = "insufficient_quota"
                    raise ProviderError(call.status)
                raise ProviderError(call.status, code in (408, 429) or code >= 500)
            result = response.json()
            if not isinstance(result, dict) or result.get("error"):
                call.status = "invalid_response"
                raise ProviderError(call.status)
            usage = result.get("usage") or {}
            call.input_tokens = usage.get(
                "input_tokens", usage.get("prompt_tokens", usage.get("total_tokens"))
            )
            call.output_tokens = usage.get(
                "output_tokens",
                usage.get("completion_tokens", 0 if call.kind == "embeddings" else None),
            )
            for value in (call.input_tokens, call.output_tokens):
                if value is not None and (type(value) is not int or value < 0):
                    call.input_tokens = call.output_tokens = None
                    break
            if call.kind == "embeddings" and call.model in EMBEDDING_USD_PER_MILLION:
                if call.input_tokens is not None:
                    call.cost_usd = round(
                        call.input_tokens * EMBEDDING_USD_PER_MILLION[call.model] / 1_000_000, 9
                    )
            elif call.kind == "embeddings":
                cost = usage.get("cost_rub", usage.get("cost"))
                call.cost_rub = float(cost) if cost is not None else None
                if call.cost_rub is not None and (not isfinite(call.cost_rub) or call.cost_rub < 0):
                    call.cost_rub = None
            else:
                details = (
                    usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
                )
                call.cached_tokens = details.get("cached_tokens", 0)
                completion = (
                    usage.get("output_tokens_details")
                    or usage.get("completion_tokens_details")
                    or {}
                )
                call.reasoning_tokens = completion.get("reasoning_tokens")
                call.cost_usd = openai_cost(call)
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
        if self.settings.reasoning_effort != "none":
            return await self._respond(messages, tools)
        data = await self._post(
            "chat/completions",
            {
                "model": self.settings.chat_model,
                "messages": messages,
                **({"tools": tools} if tools else {"response_format": {"type": "json_object"}}),
                "temperature": 0,
                "max_completion_tokens": 900,
                "stream": False,
                "store": False,
                "reasoning_effort": "none",
            },
        )
        try:
            message = data["choices"][0]["message"]
            if not isinstance(message, dict):
                raise TypeError
            return message
        except (ValueError, IndexError, KeyError, TypeError):
            raise ProviderError("invalid_completion") from None

    async def _respond(self, messages, tools):
        # При store=False возвращаем служебные элементы модели вместе с результатами
        # инструментов. Они живут только внутри запроса и не попадают в трейс.
        outputs = self._outputs.get()
        if outputs is None or not any(m.get("tool_calls") for m in messages):
            outputs = {}
            self._outputs.set(outputs)
        body = {
            "model": self.settings.chat_model,
            "input": _response_input(messages, outputs),
            "reasoning": {"effort": self.settings.reasoning_effort},
            "include": ["reasoning.encrypted_content"],
            "store": False,
            "max_output_tokens": 2400,
        }
        if tools:
            body["tools"] = [dict(type="function", strict=False, **t["function"]) for t in tools]
        else:
            body["text"] = {"format": {"type": "json_object"}}
        data = await self._post("responses", body)
        if data.get("status") != "completed":
            raise ProviderError("incomplete_response")
        try:
            items = data["output"]
            calls = []
            texts = []
            for item in items:
                if item["type"] == "function_call":
                    outputs[item["call_id"]] = items
                    calls.append(
                        {
                            "type": "function",
                            "id": item["call_id"],
                            "function": {"name": item["name"], "arguments": item["arguments"]},
                        }
                    )
                elif item["type"] == "message" and item.get("phase") != "commentary":
                    texts.extend(p["text"] for p in item["content"] if p["type"] == "output_text")
            if calls:
                return {"content": None, "tool_calls": calls}
            if texts:
                return {"content": "".join(texts)}
        except (KeyError, TypeError, AttributeError):
            raise ProviderError("invalid_completion") from None
        raise ProviderError("invalid_completion")


def _response_input(messages, outputs):
    items = []
    for msg in messages:
        role = msg["role"]
        if role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": msg["tool_call_id"],
                    "output": msg["content"],
                }
            )
        elif role == "assistant" and msg.get("tool_calls"):
            # Оркестратор может отсеять повторяющиеся вызовы или исчерпать лимит.
            ids = {call["id"] for call in msg["tool_calls"]}
            group = outputs.get(msg["tool_calls"][0]["id"])
            if not group:
                raise ProviderError("missing_tool_context")
            items.extend(o for o in group if o["type"] != "function_call" or o["call_id"] in ids)
        else:
            content = msg["content"]
            if isinstance(content, list):
                content = [
                    {"type": "input_text", "text": p["text"]}
                    if p["type"] == "text"
                    else {"type": "input_image", "image_url": p["image_url"]["url"]}
                    for p in content
                ]
                if isinstance(msg["content"], CatalogExamples):
                    content = CatalogExamples(content)
            items.append({"role": role, "content": content})
    return items
