"""Langfuse Cloud v3 (OTel) observability wrapper with structured JSON fallback."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from typing import Any

from src.contracts.constants import SPAN_ROOT_QUERY

logger = logging.getLogger("findoc.gateway.trace")


@dataclass
class RecordedSpan:
    """In-memory span record emitted to structured JSON logs and inspectable by tests."""

    name: str
    as_type: str
    started_at: float
    ended_at: float | None = None
    latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    model: str | None = None
    usage_details: dict[str, int] | None = None
    cost_details: dict[str, float] | None = None
    level: str = "DEFAULT"
    status_message: str | None = None


class SpanHandle:
    """Unified span/generation handle forwarding metadata to Langfuse v3 & local recorder."""

    def __init__(self, record: RecordedSpan, lf_span: Any | None = None) -> None:
        self.record = record
        self._lf_span = lf_span

    def set_attributes(self, metadata: dict[str, Any]) -> None:
        self.record.metadata.update(metadata)
        if self._lf_span is not None:
            try:
                self._lf_span.update(metadata=dict(self.record.metadata))
            except Exception as exc:  # noqa: BLE001
                logger.debug("Langfuse span.update skipped: %s", exc)

    def set_generation_details(
        self,
        *,
        model: str | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        cost_usd: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if model:
            self.record.model = model
        if prompt_tokens is not None or completion_tokens is not None:
            p = int(prompt_tokens or 0)
            c = int(completion_tokens or 0)
            self.record.usage_details = {"input": p, "output": c, "total": p + c}
        if cost_usd is not None:
            self.record.cost_details = {"total": round(float(cost_usd), 8)}
        if metadata:
            self.record.metadata.update(metadata)

        if self._lf_span is not None:
            try:
                update_kwargs: dict[str, Any] = {"metadata": dict(self.record.metadata)}
                if self.record.model:
                    update_kwargs["model"] = self.record.model
                if self.record.usage_details is not None:
                    update_kwargs["usage_details"] = self.record.usage_details
                if self.record.cost_details is not None:
                    update_kwargs["cost_details"] = self.record.cost_details
                self._lf_span.update(**update_kwargs)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Langfuse generation.update skipped: %s", exc)

    def set_error(self, message: str) -> None:
        self.record.level = "ERROR"
        self.record.status_message = message
        if self._lf_span is not None:
            try:
                self._lf_span.update(level="ERROR", status_message=message)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Langfuse span error update skipped: %s", exc)


class QueryTraceContext:
    """Scoped root trace for one `/v1/query` request (`findoc.query`)."""

    def __init__(
        self,
        *,
        request_id: str,
        lf_client: Any | None,
        root_span: Any | None,
        sink: list[RecordedSpan] | None = None,
    ) -> None:
        self.request_id = request_id
        self._lf_client = lf_client
        self._root_span = root_span
        self.spans: list[RecordedSpan] = []
        self._sink = sink

    def update_trace(
        self,
        *,
        output: Any = None,
        metadata: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> None:
        if self._root_span is None:
            return
        try:
            kwargs: dict[str, Any] = {}
            if output is not None:
                kwargs["output"] = output
            if metadata is not None:
                kwargs["metadata"] = metadata
            if tags is not None:
                kwargs["tags"] = tags
            if kwargs:
                self._root_span.update_trace(**kwargs)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Langfuse root update_trace skipped: %s", exc)

    @contextmanager
    def span(
        self,
        name: str,
        *,
        as_type: str = "span",
        model: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[SpanHandle]:
        """Enter a nested Langfuse v3 span or generation; never raises telemetry errors."""
        t0 = time.perf_counter()
        rec = RecordedSpan(
            name=name,
            as_type=as_type,
            started_at=t0,
            metadata=dict(metadata or {}),
            model=model,
        )
        lf_cm: Any | None = None
        lf_span: Any | None = None

        if self._lf_client is not None:
            try:
                if as_type == "generation":
                    lf_cm = self._lf_client.start_as_current_observation(
                        name=name,
                        as_type="generation",
                        model=model,
                        metadata=dict(rec.metadata),
                    )
                else:
                    lf_cm = self._lf_client.start_as_current_span(
                        name=name,
                        metadata=dict(rec.metadata),
                    )
                lf_span = lf_cm.__enter__()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Langfuse child span '%s' enter skipped: %s", name, exc)
                lf_cm = None
                lf_span = None

        handle = SpanHandle(rec, lf_span)
        exc_info: tuple[Any, Any, Any] = (None, None, None)
        try:
            yield handle
        except Exception as exc:
            handle.set_error(str(exc))
            exc_info = (type(exc), exc, exc.__traceback__)
            raise
        finally:
            rec.ended_at = time.perf_counter()
            rec.latency_ms = round((rec.ended_at - t0) * 1000.0, 3)
            rec.metadata.setdefault("latency_ms", rec.latency_ms)
            if lf_span is not None:
                with suppress(Exception):
                    lf_span.update(metadata=dict(rec.metadata))
            if lf_cm is not None:
                try:
                    lf_cm.__exit__(*exc_info)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Langfuse child span '%s' exit skipped: %s", name, exc)
            self.spans.append(rec)
            if self._sink is not None:
                self._sink.append(rec)


class GatewayTracer:
    """Factory creating Langfuse Cloud v3 traces (or structured JSON logs when unconfigured)."""

    def __init__(
        self,
        *,
        public_key: str = "",
        secret_key: str = "",
        host: str = "https://cloud.langfuse.com",
        client: Any | None = None,
        record_sink: list[RecordedSpan] | None = None,
    ) -> None:
        self._client: Any | None = client
        self._record_sink = record_sink
        self.enabled: bool = client is not None

        if self._client is None and public_key.strip() and secret_key.strip():
            try:
                from langfuse import Langfuse

                self._client = Langfuse(
                    public_key=public_key.strip(),
                    secret_key=secret_key.strip(),
                    host=host.strip() or "https://cloud.langfuse.com",
                    # Prevent Docker `/health` auto-instrumented FastAPI spans from flooding quota
                    blocked_instrumentation_scopes=["fastapi"],
                )
                self.enabled = True
                logger.info("Langfuse v3 Cloud tracing initialized (host=%s).", host)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Failed to initialize Langfuse v3 client (%s); falling back to JSON span logs.",
                    exc,
                )
                self._client = None
                self.enabled = False

    @contextmanager
    def start_query_trace(
        self,
        *,
        request_id: str,
        query: str,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[QueryTraceContext]:
        t0 = time.perf_counter()
        root_meta = {"request_id": request_id, **(metadata or {})}
        lf_cm: Any | None = None
        root_span: Any | None = None

        if self._client is not None:
            try:
                lf_cm = self._client.start_as_current_span(
                    name=SPAN_ROOT_QUERY,
                    input={"query": query},
                    metadata=root_meta,
                )
                root_span = lf_cm.__enter__()
                root_span.update_trace(
                    name=SPAN_ROOT_QUERY,
                    session_id=request_id,
                    input={"query": query},
                    metadata=root_meta,
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug("Langfuse root trace enter skipped: %s", exc)
                lf_cm = None
                root_span = None

        ctx = QueryTraceContext(
            request_id=request_id,
            lf_client=self._client if root_span is not None else None,
            root_span=root_span,
            sink=self._record_sink,
        )
        exc_info: tuple[Any, Any, Any] = (None, None, None)
        try:
            yield ctx
        except Exception as exc:
            exc_info = (type(exc), exc, exc.__traceback__)
            raise
        finally:
            total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            if lf_cm is not None:
                try:
                    lf_cm.__exit__(*exc_info)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Langfuse root trace exit skipped: %s", exc)
            logger.info(
                json.dumps(
                    {
                        "event": SPAN_ROOT_QUERY,
                        "request_id": request_id,
                        "langfuse_enabled": self.enabled,
                        "total_ms": total_ms,
                        "spans": [
                            {
                                "name": s.name,
                                "latency_ms": s.latency_ms,
                                "level": s.level,
                                "metadata": s.metadata,
                            }
                            for s in ctx.spans
                        ],
                    },
                    ensure_ascii=False,
                    default=str,
                )
            )

    def flush(self) -> None:
        if self._client is not None:
            try:
                self._client.flush()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Langfuse flush skipped: %s", exc)
