from __future__ import annotations

from collections.abc import Iterable, Iterator
from uuid import uuid4

from soca.core.turn import RuntimeResult, RuntimeRoute, RuntimeStreamEvent

from .contracts import GoalStatus, TerminalOutcome, TerminalStatus, TurnNode, TurnSource
from .errors import DuplicateTerminalError
from .events import EventStatus, EventType, WorkflowEvent, WorkflowEventStream


def terminal_from_runtime_result(result: RuntimeResult) -> TerminalOutcome:
    evidence_ids: tuple[str, ...] = ()
    unmet_criteria: tuple[str, ...] = ()
    status = TerminalStatus.ACHIEVED
    goal_status = GoalStatus.ACHIEVED
    recoverable = False
    error_code: str | None = None

    workflow_status = result.trace.workflow_status if result.trace is not None else ""
    workflow_error_code = result.trace.workflow_error_code if result.trace is not None else ""
    workflow_unmet = result.trace.workflow_unmet_criteria if result.trace is not None else ()

    if workflow_status == TerminalStatus.NEEDS_CLARIFICATION.value:
        status = TerminalStatus.NEEDS_CLARIFICATION
        goal_status = GoalStatus.WAITING_FOR_USER
        recoverable = True
        unmet_criteria = workflow_unmet or ("clarification_required",)
    elif workflow_status == TerminalStatus.BUDGET_EXHAUSTED.value:
        status = TerminalStatus.BUDGET_EXHAUSTED
        goal_status = GoalStatus.FAILED
        recoverable = True
        error_code = workflow_error_code or "workflow_budget_exhausted"
        unmet_criteria = workflow_unmet or ("complete_goal_evidence",)
    elif workflow_status == TerminalStatus.INSUFFICIENT_EVIDENCE.value:
        status = TerminalStatus.INSUFFICIENT_EVIDENCE
        goal_status = GoalStatus.FAILED
        unmet_criteria = workflow_unmet or ("complete_goal_evidence",)
    elif workflow_status in {
        TerminalStatus.SAFE_FAILURE.value,
        TerminalStatus.SYSTEM_FAILURE.value,
    }:
        status = (
            TerminalStatus.SAFE_FAILURE
            if workflow_status == TerminalStatus.SAFE_FAILURE.value
            else TerminalStatus.SYSTEM_FAILURE
        )
        goal_status = GoalStatus.FAILED
        error_code = workflow_error_code or "workflow_failed"
        unmet_criteria = workflow_unmet
    elif result.route is RuntimeRoute.CLARIFICATION:
        status = TerminalStatus.NEEDS_CLARIFICATION
        goal_status = GoalStatus.WAITING_FOR_USER
        recoverable = True
        unmet_criteria = ("clarification_required",)
    elif result.trace is not None and result.trace.evidence_completion_status == "budget_exhausted":
        status = TerminalStatus.BUDGET_EXHAUSTED
        goal_status = GoalStatus.FAILED
        recoverable = True
        error_code = result.trace.evidence_completion_reason or "evidence_budget_exhausted"
        unmet_criteria = ("complete_goal_evidence",)
    elif result.trace is not None and (
        result.trace.evidence_completion_status == "insufficient"
        or result.trace.evidence_status == "insufficient"
    ):
        status = TerminalStatus.INSUFFICIENT_EVIDENCE
        goal_status = GoalStatus.FAILED
        unmet_criteria = ("complete_goal_evidence",)
    elif result.blocked:
        status = TerminalStatus.SAFE_FAILURE
        goal_status = GoalStatus.FAILED
        error_code = "runtime_blocked"

    # Evidence decisions describe source quality, not stable evidence IDs. The
    # citation records are the runtime's canonical provenance objects, so use
    # their paths for the terminal receipt instead of probing non-existent
    # ``id`` fields on the decision dataclass.
    evidence_ids = tuple(
        dict.fromkeys(
            citation.path
            for citation in result.citations
            if isinstance(getattr(citation, "path", None), str) and citation.path.strip()
        )
    )

    return TerminalOutcome(
        status=status,
        final_text=result.response_text,
        goal_status=goal_status,
        unmet_criteria=unmet_criteria,
        evidence_ids=evidence_ids,
        recoverable=recoverable,
        route=result.route.value,
        error_code=error_code,
        metadata={
            "adapter": "runtime_result",
            "workflow_status": workflow_status or "not_run",
            "evidence_completion_status": (
                result.trace.evidence_completion_status if result.trace is not None else "not_run"
            ),
            "evidence_completion_reason": (
                result.trace.evidence_completion_reason if result.trace is not None else ""
            ),
        },
    )


def iter_runtime_events(
    source: RuntimeResult | Iterable[RuntimeStreamEvent],
    *,
    turn_id: str = "",
    goal_id: str = "",
    session_id: str = "runtime-session",
    surface: TurnSource = "chat",
) -> Iterator[WorkflowEvent]:
    run_id = turn_id.strip() or uuid4().hex
    resolved_goal_id = goal_id.strip() or f"runtime-{run_id}"
    stream = WorkflowEventStream(
        session_id=session_id,
        run_id=run_id,
        goal_id=resolved_goal_id,
        surface=surface,
    )
    yield stream.emit(
        EventType.TURN_STARTED,
        TurnNode.ADMIT,
        status=EventStatus.STARTED,
    )

    if isinstance(source, RuntimeResult):
        yield stream.emit(
            EventType.STEP_COMPLETED,
            TurnNode.SYNTHESIZE,
            status=EventStatus.COMPLETED,
            payload={"route": source.route.value},
        )
        if source.response_text.strip():
            yield stream.emit(
                EventType.ANSWER_DELTA,
                TurnNode.SYNTHESIZE,
                payload={"text": source.response_text},
            )
        yield stream.emit_terminal(terminal_from_runtime_result(source))
        return

    saw_result = False
    try:
        for event in source:
            if event.type == "result" and event.result is not None:
                saw_result = True
                yield stream.emit_terminal(terminal_from_runtime_result(event.result))
                continue
            if event.type == "token":
                yield stream.emit(
                    EventType.ANSWER_DELTA,
                    TurnNode.SYNTHESIZE,
                    payload={"text": event.text},
                )
            else:
                yield stream.emit(
                    EventType.STEP_PROGRESS,
                    TurnNode.SYNTHESIZE,
                    payload={"stream_event": event.type, "text": event.text},
                )
    except Exception as exc:  # noqa: BLE001 - event boundary must close its contract
        if isinstance(exc, DuplicateTerminalError):
            raise
        if stream.terminal_outcome is None:
            yield stream.emit_terminal(
                TerminalOutcome(
                    status=TerminalStatus.SYSTEM_FAILURE,
                    final_text="",
                    goal_status=GoalStatus.FAILED,
                    error_code="stream_error",
                    metadata={"exception_type": type(exc).__name__},
                )
            )
        return

    if not saw_result:
        yield stream.emit_terminal(
            TerminalOutcome(
                status=TerminalStatus.SYSTEM_FAILURE,
                final_text="",
                goal_status=GoalStatus.FAILED,
                error_code="missing_terminal_result",
            )
        )


__all__ = ["iter_runtime_events", "terminal_from_runtime_result"]
