import asyncio
import json

import httpx
import pytest

from domain.entities.dialog import Reply
from domain.entities.errors import ProviderError
from infrastructure.clients.models import ModelClient
from infrastructure.config import settings
from infrastructure.config.settings import Settings
from infrastructure.telemetry import result_fields


def test_independent_credentials(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "ROOT", tmp_path)
    for var in ("POLZA_API_KEY", "OPENAI_API_KEY", "OPENAI_CHAT_MODEL", "EMBEDDING_MODEL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("POLZA_CHAT_MODEL", "old-model")
    monkeypatch.setenv("POLZA_API_KEY", "embed-only")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        Settings.load()
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        Settings.load(chat=False, embeddings=True)
    monkeypatch.setenv("EMBEDDING_MODEL", "qwen/qwen3-embedding-4b")
    index = Settings.load(chat=False, embeddings=True)
    assert index.openai_api_key is None and index.embedding_model == "qwen/qwen3-embedding-4b"
    monkeypatch.delenv("POLZA_API_KEY")
    monkeypatch.setenv("OPENAI_API_KEY", "Bearer direct")
    chat = Settings.load()
    assert chat.openai_api_key.get_secret_value() == "direct"
    assert chat.polza_api_key is None and chat.chat_model == "gpt-5.4"
    monkeypatch.setenv("OPENAI_CHAT_MODEL", "gpt-5.4-mini")
    assert Settings.load().chat_model == "gpt-5.4-mini"
    with pytest.raises(ValueError, match="POLZA_API_KEY"):
        Settings.load(embeddings=True)
    monkeypatch.delenv("EMBEDDING_MODEL")
    monkeypatch.setenv("POLZA_EMBEDDING_MODEL", "qwen/qwen3-embedding-4b")
    index = Settings.load(chat=False, embeddings=True)
    assert index.embedding_model == "text-embedding-3-large"
    assert index.polza_api_key is None and index.openai_api_key.get_secret_value() == "direct"
    monkeypatch.setenv("EMBEDDING_MODEL", "unsupported")
    with pytest.raises(ValueError, match="EMBEDDING_MODEL"):
        Settings.load(embeddings=True)


@pytest.mark.parametrize(
    "model,expected", [("text-embedding-3-large", 0.00013), ("text-embedding-3-small", 0.00002)]
)
def test_openai_embeddings_endpoint_order_and_cost(model, expected):
    async def scenario():
        def respond(req):
            assert req.url == "https://api.openai.com/v1/embeddings"
            assert req.headers["authorization"] == "Bearer direct"
            assert json.loads(req.content) == {
                "model": model,
                "input": ["карта", "жетон"],
                "encoding_format": "float",
            }
            return httpx.Response(
                200,
                json={
                    "data": [{"index": 1, "embedding": [2, 1]}, {"index": 0, "embedding": [1, 2]}],
                    "usage": {"prompt_tokens": 1000, "total_tokens": 1000},
                },
            )

        client = ModelClient(Settings(openai_api_key="direct", embedding_model=model))
        await client.close()
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            client.http = http
            assert await client.embed(["карта", "жетон"]) == [[1, 2], [2, 1]]
            assert client.calls[0].cost_rub == 0
            assert client.calls[0].cost_usd == expected

    asyncio.run(scenario())


def test_openai_and_polza_separate_credentials_and_billing():
    async def scenario():
        def respond(req):
            data = json.loads(req.content)
            if req.url.host == "polza.ai":
                assert req.url.path == "/api/v1/embeddings"
                assert req.headers["authorization"] == "Bearer vectors"
                assert data["model"] == "qwen/qwen3-embedding-4b"
                assert data["input"] == "поиск" and "messages" not in data
                return httpx.Response(
                    200,
                    json={
                        "data": [{"index": 0, "embedding": [1.0, 0.0]}],
                        "usage": {"total_tokens": 2, "cost": 0.005},
                    },
                )
            assert req.url == "https://api.openai.com/v1/chat/completions"
            assert req.headers["authorization"] == "Bearer direct"
            assert data["model"] == "gpt-5.4"
            assert data["response_format"] == {"type": "json_object"}
            assert data["reasoning_effort"] == "none" and "reasoning" not in data
            assert data["max_completion_tokens"] == 900 and "max_tokens" not in data
            assert data["store"] is False
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "{}"}}],
                    "usage": {
                        "prompt_tokens": 2000,
                        "completion_tokens": 20,
                        "prompt_tokens_details": {"cached_tokens": 1024},
                    },
                },
            )

        client = ModelClient(
            Settings(
                openai_api_key="direct",
                polza_api_key="vectors",
                chat_model="gpt-5.4",
                reasoning_effort="none",
                embedding_model="qwen/qwen3-embedding-4b",
            )
        )
        await client.close()
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            client.http = http
            with client.request_calls() as calls:
                assert await client.chat([{"role": "user", "content": "JSON"}], []) == {
                    "content": "{}"
                }
                assert await client.embed(["поиск"]) == [[1, 0]]
            fields = result_fields(Reply("clarify", "Что?"), calls)
            assert fields["cost_usd"] == 0.002996
            assert fields["cost_rub"] == 0.005
            assert calls[0].cached_tokens == 1024
            assert not client.calls

    asyncio.run(scenario())


def test_no_fallback_to_polza_on_quota_error():
    async def scenario():
        def reject(request):
            assert request.url.host == "api.openai.com"
            return httpx.Response(429, json={"error": {"code": "insufficient_quota"}})

        client = ModelClient(Settings(openai_api_key="direct", polza_api_key="vectors"))
        await client.close()
        async with httpx.AsyncClient(transport=httpx.MockTransport(reject)) as http:
            client.http = http
            with pytest.raises(ProviderError, match="insufficient_quota") as exc:
                await client.chat([], [])
            assert not exc.value.retryable and len(client.calls) == 1
            assert client.calls[0].cost_usd is None

    asyncio.run(scenario())


def test_reasoning_with_images_and_filtered_tool_calls():
    async def scenario():
        def respond(req):
            data = json.loads(req.content)
            assert req.url == "https://api.openai.com/v1/responses"
            assert data["reasoning"] == {"effort": "low"} and not data["store"]
            assert "temperature" not in data and data["max_output_tokens"] == 2400
            assert data["include"] == ["reasoning.encrypted_content"]
            if "tools" in data:
                assert data["tools"][0]["name"] == "search_symbols"
                output = [{"type": "reasoning", "encrypted_content": "temporary-state"}]
                for key in ("skip", "keep"):
                    output.append(
                        {
                            "type": "function_call",
                            "call_id": key,
                            "name": "search_symbols",
                            "arguments": "{}",
                        }
                    )
            else:
                assert data["text"]["format"]["type"] == "json_object"
                assert "skip" not in str(data["input"])
                assert data["input"][-4]["encrypted_content"] == "temporary-state"
                assert data["input"][-3]["call_id"] == data["input"][-2]["call_id"] == "keep"
                assert data["input"][-1]["content"][-1] == {
                    "type": "input_image",
                    "image_url": "data:image/webp;base64,abc",
                }
                output = [{"type": "message", "content": [{"type": "output_text", "text": "{}"}]}]
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "output": output,
                    "usage": {
                        "input_tokens": 100,
                        "output_tokens": 30,
                        "input_tokens_details": {"cached_tokens": 20},
                        "output_tokens_details": {"reasoning_tokens": 21},
                    },
                },
            )

        client = ModelClient(Settings(openai_api_key="direct"))
        await client.close()
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            client.http = http
            with client.request_calls() as calls:
                msgs = [{"role": "system", "content": "JSON"}]
                msg = await client.chat(msgs, [{"function": {"name": "search_symbols"}}])
                assert "temporary-state" not in str(msg)
                msgs += [
                    {"role": "assistant", "tool_calls": msg["tool_calls"][1:]},
                    {"role": "tool", "tool_call_id": "keep", "content": "{}"},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": "data:image/webp;base64,abc"},
                            }
                        ],
                    },
                ]
                assert await client.chat(msgs, []) == {"content": "{}"}
                assert len(calls) == 2 and calls[-1].reasoning_tokens == 21
                assert calls[-1].cost_usd == 0.000655
            with client.request_calls(), pytest.raises(ProviderError, match="missing_tool_context"):
                await client.chat(msgs, [])

    asyncio.run(scenario())
