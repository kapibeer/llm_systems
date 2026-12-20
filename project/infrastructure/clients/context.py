"""Conservative local admission policy. No prompt or image content in telemetry."""

import json

from domain.entities.errors import ProviderError
from infrastructure.telemetry import span

# Application limits, not provider tokenizer estimates. Prepared images are bounded
# separately in infrastructure.pages. Never truncate tool results or drop citations.
CONTEXT_LIMIT = 240_000
IMAGE_RESERVE = 24_000
MARGIN = 4_096


def estimate(body):
    items = body.get("messages") or body.get("input") or []
    images = 0
    compact = []
    for item in items:
        parts = item.get("content")
        if isinstance(parts, list):
            content = []
            for part in parts:
                if part.get("type") in {"image_url", "input_image"}:
                    images += 1
                    content.append({"type": part["type"]})
                else:
                    content.append(part)
            item = {**item, "content": content}
        compact.append(item)
    payload = {**body, "messages" if "messages" in body else "input": compact}
    text_bytes = len(json.dumps(payload, ensure_ascii=False).encode())
    output = body.get("max_output_tokens") or body.get("max_completion_tokens", 0)
    return {
        "text_bytes": text_bytes,
        "images": images,
        "output_reserve": output,
        "budget_used": text_bytes + len(items) * 100 + images * IMAGE_RESERVE + output + MARGIN,
    }


def check_context(body):
    usage = estimate(body)
    with span("context.check", **usage, limit=CONTEXT_LIMIT):
        if usage["budget_used"] > CONTEXT_LIMIT:
            raise ProviderError("context_limit")
