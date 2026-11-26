"""T6 §9.3/§6.8: exact native-route receipts and the cold report generation.

The disk session store, the save pipeline, the gate decision/context helpers and
the real route handlers are used as shipped; only the workflow object and the
report generator are probes (they stand in for the compiled graph, exactly like
the dispatch probes of the T3 tests).

Covered acceptance:
* T6-03   — a refused save on each of the three routes: 503, memory and disk
            unchanged, no signal and no reconnect.
* T6-03b  — a cold finalize that commits and then loses the process starts
            exactly one report on the next connection.
* T6-03c  — a lost HTTP response is replayed by its click id; no second report.
* T6-03d  — the annotation and direction gates keep exactly one applied
            decision when the first signal is lost, and the route leaves the
            consumer's authority unconsumed.
* T6-03e  — a report generation record written as ``running`` before the first
            output is adopted by the original ``report_generation_id``; exactly
            one report is published, the record ends ``completed`` and the
            intent is consumed.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from backend.models.api_requests import (
    AnnotationConfirmation, DirectionChoice, IntegrationFinalizeRequest,
)
from backend.models.schemas import (
    AnalysisPhase, AnalysisState, AnnotationConfirmationState, ClusterAnnotation,
    ResearchMandate, TaskStatus,
)
from backend.routes import interaction
from backend.services import session_store, workflow_runner
from backend.services.gate_decisions import (
    begin_gate_context, bind_gate_mandate, publish_gate_presentation,
)
from backend.services.restart_intent import (
    REPORT_STATUS_COMPLETED,
    REPORT_STATUS_RUNNING,
    active_restart_intent,
    arm_restart_intent,
    begin_report_generation,
    connection_start_action,
    publish_report_generation,
    report_generation_record,
    restart_intent_of,
)
from backend.state import (
    _run_tasks, detailed_report_tasks, report_workflows, sessions, workflows,
)
from backend.tests.test_round3_batch_serialization import session_disk  # noqa: F401


@pytest.fixture(autouse=True)
def _clear_owner_registries():
    registries = (_run_tasks, detailed_report_tasks, report_workflows)
    sessions.clear()
    workflows.clear()
    for registry in registries:
        registry.clear()
    workflow_runner._report_tasks.clear()
    yield
    sessions.clear()
    workflows.clear()
    for registry in registries:
        registry.clear()
    workflow_runner._report_tasks.clear()


def _reload(path) -> AnalysisState:
    return AnalysisState.model_validate_json(path.read_bytes())


def _display(state, gate: str) -> dict:
    shown = publish_gate_presentation(state, gate, wait_seconds=-1)
    return {
        "gate_instance_id": shown["instance_id"],
        "presentation_revision": shown["presentation_revision"],
    }


def _annotation_state(session_id: str):
    state = AnalysisState(
        id=session_id, user_id="owner", current_round=1,
        lifecycle_generation=1, plan_format="text",
        analysis_phase=AnalysisPhase.EXPLORATION,
        status=TaskStatus.WAITING_ANNOTATION,
        research_mandate=ResearchMandate(objective="x", autonomy="legacy"),
    )
    state.annotation_state = AnnotationConfirmationState(
        pending=True, validation_status="completed",
        annotation_source={"partition_digest": "digest"},
        cluster_annotations=[
            ClusterAnnotation(cluster_id="0", cell_type="T", confidence="high"),
        ],
    )
    begin_gate_context(state, "annotation", round_number=1, stage="exploration")
    bind_gate_mandate(state, "annotation")
    return state, _display(state, "annotation")


def _direction_state(session_id: str):
    state = AnalysisState(
        id=session_id, user_id="owner", current_round=1,
        lifecycle_generation=1, plan_format="text",
        analysis_phase=AnalysisPhase.INNOVATION,
        status=TaskStatus.WAITING_INPUT,
        research_mandate=ResearchMandate(objective="x", autonomy="legacy"),
    )
    begin_gate_context(state, "direction", round_number=1, stage="exploration")
    bind_gate_mandate(state, "direction")
    return state, _display(state, "direction")


def _integration_state(session_id: str):
    state = AnalysisState(
        id=session_id, user_id="owner", current_round=2,
        lifecycle_generation=1, plan_format="text",
        analysis_phase=AnalysisPhase.INTEGRATION,
        status=TaskStatus.WAITING_INPUT,
        research_mandate=ResearchMandate(objective="x", autonomy="legacy"),
    )
    begin_gate_context(state, "integration", round_number=2, stage="integration")
    bind_gate_mandate(state, "integration")
    return state, _display(state, "integration")


def _bind_routes(monkeypatch, session_id, *, live=None, save=None):
    """Wire the real store/router dependencies; only auth and sockets are probes."""

    async def owner(*args, **kwargs):
        return sessions.get(session_id)

    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(
        interaction, "workflows", {session_id: live} if live is not None else {},
    )
    monkeypatch.setattr(
        interaction, "async_save_session",
        save if save is not None else session_store.async_save_session,
    )
    monkeypatch.setattr(
        interaction, "_update_session_cache", session_store.update_session_cache,
    )
    monkeypatch.setattr(interaction, "send_analysis_json", AsyncMock())
    monkeypatch.setattr(interaction, "send_gate_action_received", AsyncMock())
    notify = AsyncMock()
    monkeypatch.setattr(interaction, "notify_reconnect", notify)
    return notify


def _request(state):
    return SimpleNamespace(state=SimpleNamespace(user_id=state.user_id))


async def _refused(monkeypatch, session_disk, build, call):
    path, _writes = session_disk
    state, identity = build()
    sessions[state.id] = state
    assert await session_store.async_save_session(state.id, state, force=True) is True
    disk_before = path.read_bytes()
    memory_before = state.model_dump(mode="json")
    notify = _bind_routes(
        monkeypatch, state.id, save=AsyncMock(return_value=False),
    )
    with pytest.raises(HTTPException) as error:
        await call(state, identity)
    assert error.value.status_code == 503
    assert state.model_dump(mode="json") == memory_before
    assert path.read_bytes() == disk_before
    notify.assert_not_awaited()
    interaction.send_gate_action_received.assert_not_awaited()
    interaction.send_analysis_json.assert_not_awaited()
    return state


@pytest.mark.asyncio
async def test_t6_03_refused_annotation_confirmation_changes_nothing(
    monkeypatch, session_disk,
):
    async def call(state, identity):
        body = AnnotationConfirmation(
            annotations=[{"cluster_id": "0", "user_override": None}],
            origin="user", client_request_id="refused-annotation", **identity,
        )
        return await interaction.confirm_annotations(
            state.id, _request(state), body,
        )

    state = await _refused(
        monkeypatch, session_disk,
        lambda: _annotation_state("t6-03-annotation"), call,
    )
    assert state.gate_decision_records == []
    assert not state.annotation_state.confirmed
    assert restart_intent_of(state) is None


@pytest.mark.asyncio
async def test_t6_03_refused_direction_selection_changes_nothing(
    monkeypatch, session_disk,
):
    async def call(state, identity):
        body = DirectionChoice(
            let_pi_decide=True, origin="user",
            client_request_id="refused-direction", **identity,
        )
        return await interaction.choose_direction(state.id, _request(state), body)

    state = await _refused(
        monkeypatch, session_disk,
        lambda: _direction_state("t6-03-direction"), call,
    )
    assert state.gate_decision_records == []
    assert state.user_chosen_direction is None
    assert restart_intent_of(state) is None


@pytest.mark.asyncio
async def test_t6_03_refused_cold_finalize_changes_nothing(monkeypatch, session_disk):
    async def call(state, identity):
        body = IntegrationFinalizeRequest(
            origin="user", client_request_id="refused-finalize", **identity,
        )
        return await interaction.finalize_from_integration(
            state.id, _request(state), body,
        )

    state = await _refused(
        monkeypatch, session_disk,
        lambda: _integration_state("t6-03-finalize"), call,
    )
    assert state.gate_decision_records == []
    assert state.final_report_requested is False
    assert state.status == TaskStatus.WAITING_INPUT
    assert restart_intent_of(state) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("gate", ["annotation", "direction"])
async def test_native_wait_survives_lost_signal_and_socket_notification(
    gate, monkeypatch, session_disk,
):
    from backend.workflow.gate_protocol import wait_for_gate_presentation_or_pause

    path, _ = session_disk
    state, identity = (
        _annotation_state("live-annotation") if gate == "annotation"
        else _direction_state("live-direction")
    )
    sessions[state.id] = state
    assert await session_store.async_save_session(state.id, state, force=True)
    signal = asyncio.Event()
    live = SimpleNamespace(signal_annotation_confirmed=lambda: None, signal_continue=lambda: None)
    _bind_routes(monkeypatch, state.id, live=live)
    monkeypatch.setattr(interaction, "send_gate_action_received", AsyncMock(side_effect=ConnectionError))
    waiter = asyncio.create_task(wait_for_gate_presentation_or_pause(live, signal, state, gate))
    try:
        await asyncio.sleep(0)
        click = dict(origin="user", client_request_id="live-click", **identity)
        with pytest.raises(ConnectionError):
            if gate == "annotation":
                await interaction.confirm_annotations(state.id, _request(state), AnnotationConfirmation(
                    annotations=[{"cluster_id": "0", "user_override": None}], **click,
                ))
            else:
                await interaction.choose_direction(state.id, _request(state), DirectionChoice(
                    directions=[{"direction": "A", "notes": ""}], **click,
                ))
        assert await asyncio.wait_for(waiter, 1) == "signaled"
        assert not signal.is_set()
        assert len(_reload(path).gate_decision_records) == 1
    finally:
        waiter.cancel()
        await asyncio.gather(waiter, return_exceptions=True)


@pytest.mark.asyncio
async def test_t6_03d_annotation_click_is_recorded_once_and_replayed(
    monkeypatch, session_disk,
):
    path, writes = session_disk
    state, identity = _annotation_state("t6-03d-annotation")
    sessions[state.id] = state
    notify = _bind_routes(monkeypatch, state.id)
    request = _request(state)
    body = AnnotationConfirmation(
        annotations=[{"cluster_id": "0", "user_override": "T cell"}],
        origin="user", client_request_id="annotation-click", **identity,
    )

    first = await interaction.confirm_annotations(state.id, request, body)
    assert first.success
    committed = _reload(path)
    assert len(committed.gate_decision_records) == 1
    decision_id = committed.gate_decision_records[0].id
    assert first.data["decision_id"] == decision_id
    intent = restart_intent_of(committed)
    assert intent is not None and intent.kind == "cold_answer_redrive"
    assert intent.decision_id == decision_id
    # The route recorded the decision; only the gate may consume its authority.
    assert intent.consumed_at is None and active_restart_intent(committed) is not None
    assert notify.await_count == 1
    disk_after_first = path.read_bytes()
    writes_after_first = list(writes)

    # The first signal was lost: the same click retries after the session moved
    # on. It replays the durable result instead of applying a second decision.
    sessions[state.id] = _reload(path)
    replay = await interaction.confirm_annotations(state.id, request, body)
    assert replay.success and replay.data["decision_id"] == decision_id
    reloaded = _reload(path)
    assert len(reloaded.gate_decision_records) == 1
    assert path.read_bytes() == disk_after_first
    assert writes == writes_after_first
    assert notify.await_count == 1


@pytest.mark.asyncio
async def test_t6_03d_direction_click_is_recorded_once_and_replayed(
    monkeypatch, session_disk,
):
    path, writes = session_disk
    state, identity = _direction_state("t6-03d-direction")
    sessions[state.id] = state
    notify = _bind_routes(monkeypatch, state.id)
    request = _request(state)
    body = DirectionChoice(
        directions=[{"direction": "T cell exhaustion", "notes": "n"}],
        origin="user", client_request_id="direction-click", **identity,
    )

    first = await interaction.choose_direction(state.id, request, body)
    assert first.success
    committed = _reload(path)
    assert len(committed.gate_decision_records) == 1
    decision_id = committed.gate_decision_records[0].id
    assert first.data["decision_id"] == decision_id
    intent = restart_intent_of(committed)
    assert intent is not None and intent.kind == "cold_answer_redrive"
    assert intent.consumed_at is None
    assert notify.await_count == 1
    disk_after_first = path.read_bytes()
    writes_after_first = list(writes)

    sessions[state.id] = _reload(path)
    replay = await interaction.choose_direction(state.id, request, body)
    assert replay.success and replay.data["decision_id"] == decision_id
    assert len(_reload(path).gate_decision_records) == 1
    assert path.read_bytes() == disk_after_first
    assert writes == writes_after_first
    assert notify.await_count == 1


class _ReportProbe:
    """Stand-in for the compiled report graph: one governed publication."""

    def __init__(self):
        self.published = []
        self.calls = []

    async def generate_report(self, state, session_id):
        self.calls.append(session_id)
        record = report_generation_record(state)
        assert record is not None, "the report must be registered before it runs"
        assert record["status"] == REPORT_STATUS_RUNNING
        assert record["id"] == state.report_generation_id
        state.status = TaskStatus.COMPLETED
        state.final_summary = "report published"
        # Publication is one durable write: completion and the intent's
        # consumption leave together with the terminal status.
        assert publish_report_generation(state) is True
        await session_store.async_save_session(session_id, state, force=True)
        self.published.append(record["id"])
        return state

    async def close(self, save_runtime=True):
        return None


def _bind_report_runner(monkeypatch):
    probe = _ReportProbe()

    async def build(session_id, **kwargs):
        return probe, sessions.get(session_id)

    monkeypatch.setattr(workflow_runner, "_build_workflow_for_session", build)
    monkeypatch.setattr(
        workflow_runner, "assert_generation_writable", lambda *a, **k: None,
    )
    return probe


async def _drain_report_task(session_id: str) -> None:
    task = workflow_runner._report_tasks.get(session_id)
    if task is not None:
        await asyncio.gather(task, return_exceptions=True)
    for _ in range(200):
        if session_id not in workflow_runner._report_tasks:
            return
        await asyncio.sleep(0.005)


@pytest.mark.asyncio
async def test_t6_03b_cold_finalize_starts_exactly_one_report_after_restart(
    monkeypatch, session_disk,
):
    path, _writes = session_disk
    state, identity = _integration_state("t6-03b")
    sessions[state.id] = state
    notify = _bind_routes(monkeypatch, state.id)
    body = IntegrationFinalizeRequest(
        origin="user", client_request_id="finalize-click", **identity,
    )
    response = await interaction.finalize_from_integration(
        state.id, _request(state), body,
    )
    assert response.success

    committed = _reload(path)
    assert committed.status == TaskStatus.GENERATING_REPORT
    assert committed.final_report_requested is True
    intent = restart_intent_of(committed)
    assert intent is not None and intent.kind == "cold_report"
    generation = committed.report_generation_id
    assert generation and intent.decision_id == generation
    assert intent.consumed_at is None
    # §6.8.1: the decision, its receipt, the flag, GENERATING_REPORT and the
    # intent are one save; registering the report is the report task's job.
    assert report_generation_record(committed) is None
    assert committed.pending_gate_context["_route_receipts"]["integration"][0][
        "client_request_id"
    ] == "finalize-click"
    assert notify.await_count == 1
    assert connection_start_action(committed) == "report_only"

    # The process exits before the socket closes: only session.json survives.
    sessions.clear()
    workflows.clear()
    restored = _reload(path)
    sessions[restored.id] = restored
    probe = _bind_report_runner(monkeypatch)
    assert connection_start_action(restored) == "report_only"
    assert await workflow_runner.start_report_generation(
        restored.id, expected_state=restored,
    ) is True
    await _drain_report_task(restored.id)

    assert probe.published == [generation]
    final = _reload(path)
    record = report_generation_record(final)
    assert record["id"] == generation
    assert record["status"] == REPORT_STATUS_COMPLETED
    consumed = restart_intent_of(final)
    assert consumed.consumed_at is not None
    assert final.status == TaskStatus.COMPLETED

    # A second connection finds the completed publication and starts nothing.
    sessions[final.id] = final
    assert await workflow_runner.start_report_generation(
        final.id, expected_state=final,
    ) is False
    await _drain_report_task(final.id)
    assert probe.published == [generation]


@pytest.mark.asyncio
async def test_t6_03c_lost_finalize_response_is_replayed_without_a_second_report(
    monkeypatch, session_disk,
):
    path, writes = session_disk
    state, identity = _integration_state("t6-03c")
    sessions[state.id] = state
    notify = _bind_routes(monkeypatch, state.id)
    body = IntegrationFinalizeRequest(
        origin="user", client_request_id="finalize-click", **identity,
    )
    request = _request(state)
    first = await interaction.finalize_from_integration(state.id, request, body)
    assert first.success
    disk_after_first = path.read_bytes()
    writes_after_first = list(writes)
    generation = _reload(path).report_generation_id

    sessions[state.id] = _reload(path)
    replay = await interaction.finalize_from_integration(state.id, request, body)
    assert replay.success
    assert replay.data["decision_id"] == first.data["decision_id"]
    assert path.read_bytes() == disk_after_first
    assert writes == writes_after_first
    assert notify.await_count == 1
    restored = _reload(path)
    assert len([
        record for record in restored.gate_decision_records
        if record.gate == "integration"
    ]) == 1
    assert report_generation_record(restored) is None

    sessions[restored.id] = restored
    probe = _bind_report_runner(monkeypatch)
    assert await workflow_runner.start_report_generation(
        restored.id, expected_state=restored,
    ) is True
    await _drain_report_task(restored.id)
    assert probe.published == [generation]


@pytest.mark.asyncio
async def test_t6_03e_running_report_record_is_adopted_after_a_crash(
    monkeypatch, session_disk,
):
    path, _writes = session_disk
    state = AnalysisState(
        id="t6-03e", user_id="owner", current_round=2,
        lifecycle_generation=1, plan_format="text",
        analysis_phase=AnalysisPhase.INTEGRATION,
        status=TaskStatus.GENERATING_REPORT,
        research_mandate=ResearchMandate(objective="x", autonomy="legacy"),
    )
    await arm_restart_intent(
        state, "cold_report", decision_id="generation-7", source="test",
    )
    record, created = begin_report_generation(state, source="test")
    assert created and record["status"] == REPORT_STATUS_RUNNING
    assert record["id"] == "generation-7"
    assert await session_store.async_save_session(
        state.id, state, force=True,
    ) is True
    # Terminate before the first output.
    sessions[state.id] = _reload(path)
    probe = _bind_report_runner(monkeypatch)
    assert await workflow_runner.start_report_generation(
        state.id, expected_state=sessions[state.id],
    ) is True
    await _drain_report_task(state.id)

    final = _reload(path)
    assert probe.published == ["generation-7"], "exactly one report is published"
    assert final.report_generation_id == "generation-7"
    adopted = report_generation_record(final)
    assert adopted["id"] == "generation-7"
    assert adopted["status"] == REPORT_STATUS_COMPLETED
    assert adopted["attempts"] >= 2, "the restarted run adopted, not replaced, it"
    assert restart_intent_of(final).consumed_at is not None
    assert final.status == TaskStatus.COMPLETED


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["legacy_cold_metadata", "ordinary", "partial_report_approval"])
async def test_pointer_published_before_terminal_session_save(monkeypatch, session_disk, kind):
    from backend.services.report import paths
    from backend.services.report.output_generation import (
        ReportGenerationTransaction, report_publication_owner, resolve_current_report_dir,
    )
    from backend.tests.test_report_generation_transaction import _fill_generation
    from backend.workflow.core import SingleCellAnalysisWorkflow

    path, _ = session_disk
    state, _ = _integration_state("t6-artifact")
    state.final_report_requested = True
    if kind == "legacy_cold_metadata":
        await arm_restart_intent(state, "cold_report", decision_id="decision-a")
    state.status = TaskStatus.GENERATING_REPORT
    begin_report_generation(state, source=kind)
    await session_store.async_save_session(state.id, state, force=True)
    output = path.parent / "report"
    transaction = ReportGenerationTransaction(output)
    report = _fill_generation(transaction, "final")
    metadata_key = "cold_report_publication" if kind == "legacy_cold_metadata" else "report_publication"
    report[metadata_key] = report_publication_owner(state)
    published = transaction.commit_report(report)

    reloaded = _reload(path)
    monkeypatch.setattr(paths, "resolve_report_output_dir", lambda *_: output)

    async def sync(current, change, *, raise_on_save_error):
        assert raise_on_save_error
        assert await session_store.async_save_session(current.id, current, force=True)
    owner = SimpleNamespace(session_id=state.id, _send_state_sync=sync, initialize=AsyncMock())
    await SingleCellAnalysisWorkflow.generate_report(owner, reloaded, state.id)
    owner.initialize.assert_not_awaited()
    assert resolve_current_report_dir(output) == published
    assert _reload(path).report_generation["status"] == REPORT_STATUS_COMPLETED
    if kind == "legacy_cold_metadata":
        assert _reload(path).restart_intent.consumed_at
    assert not _reload(path).final_report_requested


@pytest.mark.asyncio
async def test_refused_terminal_report_save_preserves_recovery_authority(session_disk):
    from backend.workflow.reporting_parts.final_report import FinalReportMixin

    path, _ = session_disk
    state, _ = _integration_state("t6-terminal-write")
    await arm_restart_intent(state, "cold_report", decision_id="terminal-write")
    begin_report_generation(state)
    assert await session_store.async_save_session(state.id, state, force=True)
    owner = SimpleNamespace(
        _set_status=lambda target, status: setattr(target, "status", status),
        _send_state_sync=AsyncMock(side_effect=OSError("refused")),
    )
    with pytest.raises(OSError, match="refused"):
        await FinalReportMixin._commit_report_publication(owner, state)
    for candidate in (state, _reload(path)):
        assert candidate.status == TaskStatus.GENERATING_REPORT
        assert candidate.report_generation["status"] == REPORT_STATUS_RUNNING
        assert active_restart_intent(candidate).kind == "cold_report"
