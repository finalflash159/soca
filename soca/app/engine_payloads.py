"""Protocol payload shaping for the NDJSON engine.

Everything here is independent of engine state: the collaborator protocols the
engine is constructed with, the NDJSON writer, and the pure functions that turn
runtime objects into protocol frames. None of it reads or writes a `SocaEngine`
attribute, which is why it can live in its own module.

`soca.app.engine` re-exports every name below, so existing imports of
`soca.app.engine._ProtocolWriter` and friends keep working unchanged.
"""

from __future__ import annotations

import dataclasses
import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, TextIO

import numpy as np

from soca.app.text_runtime import TextRuntimeBundle, TextRuntimeConfig
from soca.config import LlmSettings
from soca.core.workflow import ActiveGoalStore, TurnNode, WorkflowEventStream
from soca.llm.factory import EngineBuilder
from soca.llm.providers import LLMProvider, RemoteModelInfo
from soca.memory import SessionMemory

# --- collaborator protocols ---------------------------------------------------


class LlmSecretStore(Protocol):
    def get_key(self, provider_key: str) -> str | None: ...

    def set_key(self, provider_key: str, value: str) -> None: ...

    def has_key(self, provider_key: str) -> bool: ...

    @staticmethod
    def mask(value: str) -> str: ...


class TextRuntimeBuilder(Protocol):
    def __call__(
        self,
        config: TextRuntimeConfig,
        *,
        session_memory: SessionMemory | None,
        llm_settings: LlmSettings,
        secret_store: LlmSecretStore,
        engine_factory: EngineBuilder,
        active_goal_store: ActiveGoalStore,
    ) -> TextRuntimeBundle: ...


SettingsLoader = Callable[[], LlmSettings]
SettingsSaver = Callable[[LlmSettings], None]
VoiceProfileSaver = Callable[[str], None]
CatalogFetcher = Callable[[LLMProvider, str], list[RemoteModelInfo]]


@dataclasses.dataclass
class _TurnProgressContext:
    surface: str
    run_id: str
    goal_id: str
    workflow: WorkflowEventStream
    sequence: int = 0


# --- writer -------------------------------------------------------------------


def _sanitize(value: Any) -> Any:
    """Coerce an event payload into JSON-safe data, never raising."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return {"ndarray": list(value.shape)}
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _sanitize(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(k): _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_sanitize(v) for v in value]
    return str(value)


class _ProtocolWriter:
    """Serialized NDJSON writer; safe to call from worker threads."""

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self._lock = threading.Lock()

    def emit(self, payload: dict[str, Any]) -> None:
        # The protocol can be run directly by a Windows console, whose default
        # text encoding is commonly a legacy code page (for example cp1252).
        # ASCII-escaped JSON remains valid UTF-8 NDJSON and lets every JSON
        # consumer recover the original Unicode text without relying on that
        # console encoding.
        line = json.dumps(_sanitize(payload), ensure_ascii=True)
        with self._lock:
            self._stream.write(line + "\n")
            self._stream.flush()


# --- stage and status mapping -------------------------------------------------


def _memory_protocol_mode(
    mode: object,
    degraded_reason: object,
    hit_count: object,
) -> str:
    if degraded_reason or mode == "degraded":
        return "degraded"
    if mode == "retrieved":
        return "retrieved"
    if mode == "degraded":
        return "degraded"
    return "none"


def _progress_phase_for_stage(stage: str) -> str:
    """Collapse internal runtime stages into stable UI-facing phases."""

    if stage == "input_guardrail":
        return "analyzing"
    if stage == "tool_router":
        return "routing"
    if stage in {"memory_context", "memory_archive_context"} or stage.startswith("tool:memory."):
        return "memory"
    if stage == "knowledge_context" or stage.startswith("tool:knowledge."):
        return "retrieval"
    if stage.startswith("tool:"):
        return "tool"
    if stage == "llm":
        return "synthesis"
    if stage.startswith("evidence_completion:"):
        return "validation"
    if stage in {
        "output_guardrail",
        "tool_input_guardrail",
        "tool_output_guardrail",
    }:
        return "validation"
    return "analyzing"


def _terminal_status_for_result(result: Any) -> str:
    route = getattr(getattr(result, "route", None), "value", "")
    if route == "clarification":
        return "needs_clarification"
    trace = getattr(result, "trace", None)
    if getattr(trace, "evidence_completion_status", "") == "budget_exhausted":
        return "budget_exhausted"
    if getattr(trace, "evidence_completion_status", "") == "insufficient":
        return "insufficient_evidence"
    if getattr(trace, "evidence_status", "") == "insufficient":
        return "insufficient_evidence"
    if bool(getattr(result, "blocked", False)):
        return "safe_failure"
    return "achieved"


def _workflow_node_for_phase(phase: str) -> TurnNode:
    return {
        "preparing": TurnNode.ADMIT,
        "analyzing": TurnNode.RESOLVE_GOAL,
        "routing": TurnNode.CHOOSE_CAPABILITY,
        "memory": TurnNode.EXECUTE_ACTION,
        "retrieval": TurnNode.EXECUTE_ACTION,
        "tool": TurnNode.EXECUTE_ACTION,
        "synthesis": TurnNode.SYNTHESIZE,
        "validation": TurnNode.VERIFY_ANSWER,
        "speech": TurnNode.FINALIZE,
        "complete": TurnNode.FINALIZE,
    }.get(phase, TurnNode.ADMIT)


# --- protocol frames ----------------------------------------------------------


def _retrieval_trace_payload(
    result: Any, trace: Any, hits: tuple[Any, ...] | list[Any]
) -> dict[str, Any]:
    columns: dict[str, list[dict[str, Any]]] = {}
    fused: list[dict[str, Any]] = []
    for hit in hits:
        backend = str(getattr(hit, "retrieval_backend", "unknown") or "unknown")
        item: dict[str, Any] = {
            "path": str(getattr(getattr(hit, "document", None), "path", ""))[:240],
            "score": float(getattr(hit, "score", 0.0)),
        }
        for field in ("sparse_score", "dense_score", "fusion_score"):
            value = getattr(hit, field, None)
            if value is not None:
                item[field] = float(value)
        columns.setdefault(backend, []).append(item)
        fused.append(
            {
                "path": item["path"],
                "picked": True,
                "backend": backend,
                "score": item["score"],
            }
        )
    decision = next(
        (
            item
            for item in getattr(trace, "evidence_decisions", ())
            if getattr(item, "source", None) == "knowledge"
        ),
        None,
    )
    return {
        "event": "retrieval_trace",
        "query": getattr(getattr(result, "frame", None), "text", ""),
        "tier": (
            trace.tool_router_tier
            if trace.tool_router_tier in {"deterministic", "semantic", "llm", "none"}
            else "none"
        ),
        "latency_ms": trace.stage_latencies_ms.get("knowledge", 0.0),
        "columns": [
            {"source": source, "hits": source_hits} for source, source_hits in columns.items()
        ],
        "fused": fused,
        "rejected_count": int(getattr(decision, "rejected_count", 0) or 0),
        "evidence": decision.as_dict() if decision is not None else None,
    }


def _model_protocol_payload(model: RemoteModelInfo) -> dict[str, Any]:
    """Expose only the catalog fields consumed by the external UI.

    ``RemoteModelInfo.supported_parameters`` is useful to the LLM adapter, but
    it is not part of the UI protocol. Omitting it keeps the OpenRouter catalog
    event compact enough for a single NDJSON frame.
    """
    return {
        "id": model.id,
        "label": model.label,
        "context_length": model.context_length,
        "price_prompt_per_1m": model.price_prompt_per_1m,
        "price_completion_per_1m": model.price_completion_per_1m,
        "pricing_source": model.pricing_source,
        "max_output_tokens": model.max_output_tokens,
        "reasoning_supported": model.reasoning_supported,
        "reasoning_mandatory": model.reasoning_mandatory,
    }


def _session_snapshot_payload(snapshot: Any, *, event: str) -> dict[str, Any]:
    """Expose durable transcript data without leaking internal checkpoints."""
    return {
        "event": event,
        "session": dataclasses.asdict(snapshot.session),
        "turns": [dataclasses.asdict(turn) for turn in snapshot.turns],
        "next_turn_cursor": snapshot.next_turn_cursor,
    }


__all__ = [
    "CatalogFetcher",
    "LlmSecretStore",
    "SettingsLoader",
    "SettingsSaver",
    "TextRuntimeBuilder",
    "VoiceProfileSaver",
    "_ProtocolWriter",
    "_TurnProgressContext",
    "_memory_protocol_mode",
    "_model_protocol_payload",
    "_progress_phase_for_stage",
    "_retrieval_trace_payload",
    "_sanitize",
    "_session_snapshot_payload",
    "_terminal_status_for_result",
    "_workflow_node_for_phase",
]
