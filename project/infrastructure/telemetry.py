"""OpenTelemetry. Only the local eval recorder can capture text and replay payloads."""

import json
import logging
import os
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import StatusCode

from domain.entities.dialog import EVIDENCE_GAPS
from infrastructure.config.settings import LOCAL

_current = ContextVar("request", default=None)
_log = logging.getLogger(__name__)


def digest(text):
    return sha256(text.encode()).hexdigest()[:16]


class Capture(SpanProcessor):
    def on_end(self, span):
        request = _current.get()
        if request is None:
            return
        request["spans"].append(
            {
                "id": format(span.context.span_id, "016x"),
                "parent": format(span.parent.span_id, "016x") if span.parent else None,
                "name": span.name,
                "ms": round((span.end_time - span.start_time) / 1e6, 3),
                **dict(span.attributes),
            }
        )


provider = TracerProvider(resource=Resource.create({"service.name": "board-game-bot"}))
provider.add_span_processor(Capture())
tracer = provider.get_tracer("boardgame")


def configure_export():
    # Только явное подключение. Переменные окружения читает стандартный OTLP-экспортёр.
    if os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"):
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))


@contextmanager
def span(name, **attrs):
    # Не записываем исключения автоматически: в них могут быть URL Telegram или текст.
    with tracer.start_as_current_span(
        name,
        attributes={k: v for k, v in attrs.items() if v is not None},
        record_exception=False,
        set_status_on_exception=False,
    ) as current:
        try:
            yield current
        except BaseException as exc:
            current.set_attribute("error_type", type(exc).__name__)
            current.set_status(StatusCode.ERROR)
            raise


@contextmanager
def request(channel, **attrs):
    record = {
        "channel": channel,
        "spans": [],
        "started_utc": datetime.now(UTC).isoformat(),
        **attrs,
    }
    token = _current.set(record)
    start = perf_counter()
    try:
        with span("question", channel=channel, **attrs) as root:
            record["trace_id"] = format(root.get_span_context().trace_id, "032x")
            try:
                yield record
            except BaseException:
                record["action"] = "error"
                raise
            finally:
                record["elapsed_ms"] = round(
                    (perf_counter() - start) * 1000 + record.get("queued_ms", 0), 3
                )
                record["fallbacks"] = sum(s.get("fallback") == "bm25" for s in record["spans"])
                if record.get("action") == "error":
                    root.set_status(StatusCode.ERROR)
                for key in (
                    "action",
                    "reason",
                    "gap",
                    "refusal_explanation",
                    "rules_seen",
                    "search_status",
                    "elapsed_ms",
                    "cost_rub",
                    "cost_usd",
                    "steps",
                    "input_tokens",
                    "output_tokens",
                    "model",
                    "edition",
                    "tools",
                    "tool_errors",
                    "api_calls",
                    "api_errors",
                    "embedding_calls",
                    "embedding_errors",
                    "fallbacks",
                    "history_count",
                    "history_after",
                    "evicted",
                ):
                    if record.get(key) is not None:
                        root.set_attribute(key, record[key])
    finally:
        _current.reset(token)


def recording():
    return (_current.get() or {}).get("channel") == "eval"


def capture(event, **details):
    """Записи для воспроизведения доступны только в прогоне на тестовых данных."""
    if recording():
        event.update(details)


class Log:
    def __init__(self, directory: Path = LOCAL / "telemetry"):
        self.directory = directory
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.cleanup()

    def cleanup(self):
        cutoff = (datetime.now(UTC) - timedelta(days=30)).date().isoformat()
        for path in self.directory.glob("????-??-??.jsonl"):
            if path.stem <= cutoff:
                path.unlink(missing_ok=True)

    def write(self, event):
        now = datetime.now(UTC)
        path = self.directory / f"{now.date()}.jsonl"
        try:
            with open(
                path, "a", encoding="utf-8", opener=lambda name, flags: os.open(name, flags, 0o600)
            ) as f:
                f.write(
                    json.dumps({"timestamp": now.isoformat(), **event}, ensure_ascii=False) + "\n"
                )
        except OSError:
            _log.error("Не удалось записать техническое событие")


PUBLIC_STEP_FIELDS = {
    "type",
    "phase",
    "step",
    "status",
    "tool",
    "attempt",
    "ms",
    "rule_ids",
    "symbol_ids",
    "prompt",
    "gap",
}


def public_steps(trace):
    # Никаких аргументов инструмента, расшифровок фото и ответов модели в логах бота.
    return [{k: v for k, v in e.items() if k in PUBLIC_STEP_FIELDS} for e in trace]


def api_fields(calls):
    embeddings = [c for c in calls if c["kind"] == "embeddings"]
    return {
        "api_calls": len(calls),
        "api_errors": sum(c["status"] != "ok" for c in calls),
        "embedding_calls": len(embeddings),
        "embedding_errors": sum(c["status"] != "ok" for c in embeddings),
    }


def refusal_fields(reason, trace):
    """Only fixed labels and observed retrieval facts go to Telegram logs and OTLP."""
    rules = {key for step in trace for key in step.get("rule_ids", ())}
    tools = [step for step in trace if step["type"] == "tool"]
    status = "hits" if rules else "not_run"
    if tools and not rules:
        status = "empty" if any(t["status"] == "ok" for t in tools) else "failed"
    result = {"rules_seen": len(rules), "search_status": status}
    if reason == "no_evidence":
        last = trace[-1] if trace else {}
        gap = last.get("gap")
        result["gap"] = gap if gap in EVIDENCE_GAPS else "unspecified"
        explanation = EVIDENCE_GAPS.get(gap, "Модель не указала, чего не хватило.")
    else:
        explanation = {
            "strategy": "Запрос совета по выбору хода.",
            "out_of_scope": "Запрос выходит за рамки официальных правил.",
            "unrelated_image": "Модель сочла фото посторонним.",
            "unsupported": "Игра или редакция отсутствует в базе.",
            "no_match": "Поиск не нашёл подходящего фрагмента.",
            "budget": "Исчерпан лимит шагов или вызовов инструментов.",
        }.get(reason, "Причина отказа не указана.")
    return {**result, "refusal_explanation": explanation}


def result_fields(reply, calls):
    tools = [item for item in reply.trace if item["type"] == "tool"]
    models = [item for item in reply.trace if item["type"] == "model"]

    def total(key):
        numbers = [getattr(call, key) for call in calls]
        return round(sum(numbers), 9) if None not in numbers else None

    return {
        **api_fields([vars(c) for c in calls]),
        **(refusal_fields(reply.reason, reply.trace) if reply.action == "refuse" else {}),
        "action": reply.action,
        "reason": reply.reason,
        "steps": len(models),
        "tools": len(tools),
        "tool_errors": sum(t.get("status") != "ok" for t in tools),
        "cost_rub": total("cost_rub"),
        "cost_usd": total("cost_usd"),
        "input_tokens": total("input_tokens"),
        "output_tokens": total("output_tokens"),
        "pages": len(reply.citations),
        "invalid_format": sum(m.get("status") == "invalid_format" for m in models),
    }
