"""Conservative local admission policy. No prompt or image content in telemetry."""

import json

from domain.entities.dialog import CatalogExamples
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
    """Fit the outgoing request without mutating the agent's message history."""
    usage = estimate(body)
    initial = usage["budget_used"]
    omitted = []
    if initial > CONTEXT_LIMIT:
        key = "messages" if "messages" in body else "input"
        items = body[key] = list(body.get(key, []))
        for i in reversed(range(len(items))):
            parts = items[i].get("content")
            if not isinstance(parts, CatalogExamples):
                continue
            while usage["budget_used"] > CONTEXT_LIMIT and len(parts) >= 3:
                omitted.append(parts[-2]["text"])
                parts = CatalogExamples(parts[:-2])
                if len(parts) == 1:
                    items.pop(i)
                else:
                    items[i] = {**items[i], "content": parts}
                usage = estimate(body)
    with span("context.check", **usage, limit=CONTEXT_LIMIT) as check:
        if omitted:
            check.set_attribute("budget_before", initial)
            check.set_attribute("omitted_reference_ids", omitted)
        if usage["budget_used"] > CONTEXT_LIMIT:
            raise ProviderError("context_limit")
