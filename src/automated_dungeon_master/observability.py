"""Structured JSON logging, OpenTelemetry tracing, and PII redaction pipeline.

Provides production-grade observability for the Automated Dungeon Master:
- Structured JSON logging via ``structlog`` (with a stdlib JSON fallback when
  ``structlog`` is not installed).
- Distributed tracing via ``opentelemetry-api`` and ``opentelemetry-sdk``,
  attaching trace/span correlation IDs to structured logs and workflow traces.
- Deterministic PII and secret redaction across logs, OpenTelemetry span
  attributes, and JSONL execution trace payloads.
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
from collections.abc import Iterator, Mapping
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
)

try:
    import structlog
except ImportError:  # pragma: no cover - optional fallback when structlog absent
    structlog = None  # type: ignore[assignment]

_SERVICE_NAME = "automated-dungeon-master"

# Ordered PII and credential scrubbing rules applied to all telemetry surfaces.
_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "[REDACTED_API_KEY]",
        re.compile(r"\b(?:AIza[0-9A-Za-z_-]{20,}|sk-[0-9A-Za-z_-]{16,})\b"),
    ),
    (
        "Bearer [REDACTED_TOKEN]",
        re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{12,}\b", re.IGNORECASE),
    ),
    (
        "[REDACTED_EMAIL]",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    (
        "[REDACTED_SSN]",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    ),
    (
        "[REDACTED_CARD]",
        re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
    ),
    (
        "[REDACTED_PHONE]",
        re.compile(
            r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\w)"
        ),
    ),
    (
        "[REDACTED_IP]",
        re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    ),
)

_SENSITIVE_KEY_MARKERS = (
    "api_key",
    "apikey",
    "password",
    "secret",
    "token",
    "credential",
    "authorization",
)


def redact_pii_text(text: str) -> str:
    """Redacts emails, phones, SSNs, cards, IPs, and API keys from text.

    Args:
        text: Arbitrary string that may contain PII or credential tokens.

    Returns:
        Sanitized string with matched patterns replaced by explicit redaction
        placeholders.
    """
    sanitized = text
    for placeholder, pattern in _PII_PATTERNS:
        sanitized = pattern.sub(placeholder, sanitized)
    return sanitized


def redact_pii_value(value: Any, *, key_hint: str = "") -> Any:
    """Recursively scrubs PII and sensitive key values from nested payloads.

    Args:
        value: Scalar, mapping, or sequence to sanitize.
        key_hint: Optional enclosing field name used to mask sensitive keys
            such as ``api_key`` or ``authorization``.

    Returns:
        Sanitized copy preserving container structure.
    """
    lower_key = key_hint.lower()
    # Preserve benign domain keys like "secrets_and_clues_pool" or NPC "secret".
    if (
        key_hint
        and lower_key not in ("secret", "secrets_and_clues_pool")
        and any(marker in lower_key for marker in _SENSITIVE_KEY_MARKERS)
    ):
        return "[REDACTED_SECRET]"
    if isinstance(value, str):
        return redact_pii_text(value)
    if isinstance(value, Mapping):
        return {
            str(k): redact_pii_value(v, key_hint=str(k))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact_pii_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_pii_value(item) for item in value)
    return value


def current_trace_context() -> dict[str, str]:
    """Returns active OpenTelemetry ``trace_id`` and ``span_id`` hex strings."""
    span = trace.get_current_span()
    ctx = span.get_span_context() if span is not None else None
    if ctx is None or not ctx.is_valid:
        return {}
    return {
        "trace_id": format(ctx.trace_id, "032x"),
        "span_id": format(ctx.span_id, "016x"),
    }


def _structlog_add_otel_context(
    _logger: Any, _method_name: str, event_dict: dict[str, Any]
) -> dict[str, Any]:
    """Structlog processor injecting active OpenTelemetry trace/span IDs."""
    event_dict.update(current_trace_context())
    return event_dict


def _structlog_redact_pii(
    _logger: Any, _method_name: str, event_dict: dict[str, Any]
) -> dict[str, Any]:
    """Structlog processor scrubbing PII and secrets from every log field."""
    return {
        key: redact_pii_value(val, key_hint=key)
        for key, val in event_dict.items()
    }


class _StdlibJsonFormatter(logging.Formatter):
    """Fallback JSON log formatter with OTel correlation and PII redaction."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "level": record.levelname.lower(),
            "logger": record.name,
            "event": redact_pii_text(record.getMessage()),
            **current_trace_context(),
        }
        return json.dumps(payload, default=str)


def configure_observability(
    *,
    service_name: str = _SERVICE_NAME,
    log_level: int = logging.WARNING,
    span_exporter: SpanExporter | None = None,
    enable_console_spans: bool = False,
    use_simple_span_processor: bool = False,
) -> TracerProvider:
    """Configures OpenTelemetry tracing and structured JSON logging with PII redaction.

    Args:
        service_name: Logical OpenTelemetry ``service.name`` resource attribute.
        log_level: Minimum Python logging level.
        span_exporter: Optional custom OpenTelemetry ``SpanExporter`` (for
            example ``InMemorySpanExporter`` in tests or an OTLP exporter in
            production).
        enable_console_spans: When True and ``span_exporter`` is None, attaches
            a ``ConsoleSpanExporter`` to emit spans to stdout.
        use_simple_span_processor: If True, exports spans synchronously via
            ``SimpleSpanProcessor`` (useful in tests and short-lived CLI runs).

    Returns:
        The configured OpenTelemetry ``TracerProvider``.
    """
    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(resource=resource)

    exporter = span_exporter
    if exporter is None and enable_console_spans:
        exporter = ConsoleSpanExporter()

    if exporter is not None:
        processor = (
            SimpleSpanProcessor(exporter)
            if use_simple_span_processor
            else BatchSpanProcessor(exporter)
        )
        provider.add_span_processor(processor)

    # Set global provider if none has been configured yet; callers can also use
    # the returned provider directly (for example in isolated unit tests).
    if isinstance(trace.get_tracer_provider(), trace.ProxyTracerProvider):
        trace.set_tracer_provider(provider)

    if structlog is not None:
        structlog.configure(
            processors=[
                structlog.contextvars.merge_contextvars,
                structlog.processors.add_log_level,
                structlog.processors.TimeStamper(fmt="iso", utc=True),
                _structlog_add_otel_context,
                _structlog_redact_pii,
                structlog.processors.JSONRenderer(),
            ],
            wrapper_class=structlog.make_filtering_bound_logger(log_level),
            cache_logger_on_first_use=False,
        )
    else:
        root_logger = logging.getLogger()
        root_logger.setLevel(log_level)
        if not root_logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(_StdlibJsonFormatter())
            root_logger.addHandler(handler)

    return provider


def get_structured_logger(name: str) -> Any:
    """Returns a PII-redacting structured JSON logger for ``name``."""
    if structlog is not None:
        return structlog.get_logger(name)
    return logging.getLogger(name)


def get_tracer(
    name: str = "automated_dungeon_master",
    *,
    tracer_provider: TracerProvider | None = None,
) -> trace.Tracer:
    """Returns an OpenTelemetry tracer bound to ``tracer_provider`` or global."""
    if tracer_provider is not None:
        return tracer_provider.get_tracer(name)
    return trace.get_tracer(name)


@contextlib.contextmanager
def traced_span(
    span_name: str,
    *,
    attributes: Mapping[str, Any] | None = None,
    tracer_provider: TracerProvider | None = None,
) -> Iterator[trace.Span]:
    """Starts an OpenTelemetry span with PII-redacted primitive attributes."""
    tracer = get_tracer(tracer_provider=tracer_provider)
    with tracer.start_as_current_span(span_name) as span:
        if attributes:
            for key, raw_val in attributes.items():
                clean_val = redact_pii_value(raw_val, key_hint=key)
                if isinstance(clean_val, (bool, int, float, str)):
                    span.set_attribute(key, clean_val)
                else:
                    span.set_attribute(key, json.dumps(clean_val, default=str))
        yield span
