"""Annotation gate decisions, override semantics, and stop record-only behavior."""
import asyncio
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.models.api_requests import AnnotationConfirmation
from backend.models.schemas import (
    AnalysisPhase,
    AnalysisState,
    AnnotationConfirmationState,
    ClusterAnnotation,
    GateDecision,
    ResearchMandate,
    RunBudget,
    TaskStatus,
)
from backend.services.gate_decisions import (
    apply_annotation_confirmation,
    begin_gate_context,
    gate_context,
    gate_decision_id,
    publish_gate_presentation,
    record_gate_decision,
)


def _state():
    state = AnalysisState(
        plan_format="text",
        user_id="owner",
        current_round=1,
        analysis_phase=AnalysisPhase.EXPLORATION,
        status=TaskStatus.WAITING_ANNOTATION,
    )
    state.annotation_state = AnnotationConfirmationState(
        cluster_annotations=[
            ClusterAnnotation(cluster_id="0", cell_type="T cell", confidence="high"),
            ClusterAnnotation(cluster_id="1", cell_type="B cell", confidence="low"),
            ClusterAnnotation(cluster_id="2", cell_type="NK", confidence="medium"),
        ],
        pending=True,
    )
    begin_gate_context(state, "annotation", round_number=1, stage="exploration")
    return state


def _identity(state):
    context = gate_context(state, "annotation")
    if context.get("presentation_revision") is None:
        publish_gate_presentation(state, "annotation", wait_seconds=-1)
        context = gate_context(state, "annotation")
    return {
        "origin": "user",
        "hard_wait_confirmed": True,
        "gate_instance_id": context.get("instance_id"),
        "presentation_revision": context.get("presentation_revision"),
    }


@pytest.mark.asyncio
async def test_route_confirm_records_user_and_keeps_fields(monkeypatch):
    from backend.routes import interaction
    from backend.routes import _helpers

    state = _state()
    request = SimpleNamespace(state=SimpleNamespace(user_id="owner"))
    workflow = MagicMock()

    async def owner(*args, **kwargs):
        return state

    async def save(session_id, saved_state, *, force):
        assert force is True
        assert saved_state.gate_decision_records
        return True

    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(interaction, "workflows", {"s": workflow})
    monkeypatch.setattr(interaction, "async_save_session", save)
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(_helpers, "send_analysis_json", AsyncMock())

    response = await interaction.confirm_annotations(
        "s",
        request,
        AnnotationConfirmation(annotations=[
            {"cluster_id": "0", "user_override": "T cell"},
            {"cluster_id": "1", "user_override": "$$$"},
            {"cluster_id": "2"},
        ], **_identity(state)),
    )
    assert response.success is True
    record = state.gate_decision_records[0]
    assert record.actor == "user"
    assert record.action == {"overrides": ["0"]}
    assert state.annotation_state.confirmed is True
    assert state.annotation_state.pending is False
    assert state.annotation_state.cluster_annotations[0].user_confirmed is True
    assert state.annotation_state.cluster_annotations[1].user_override == ""
    assert state.annotation_state.cluster_annotations[1].user_confirmed is True
    assert state.annotation_state.cluster_annotations[2].user_confirmed is True
    assert state.annotation_record.auto_confirmed is False
    assert state.annotation_record.decision_id == record.id


@pytest.mark.asyncio
async def test_route_ignores_unmatched_nonstring_override(monkeypatch):
    from backend.routes import interaction
    from backend.routes import _helpers

    state = _state()
    request = SimpleNamespace(state=SimpleNamespace(user_id="owner"))
    workflow = MagicMock()

    async def owner(*args, **kwargs):
        return state

    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(interaction, "workflows", {"s": workflow})
    monkeypatch.setattr(interaction, "async_save_session", AsyncMock(return_value=True))
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(_helpers, "send_analysis_json", AsyncMock())

    before = state.annotation_state.model_dump()
    response = await interaction.confirm_annotations(
        "s",
        request,
        AnnotationConfirmation(annotations=[
            {"cluster_id": "missing", "user_override": {"not": "a string"}},
            {"cluster_id": 0, "user_override": "numeric zero"},
        ], **_identity(state)),
    )
    assert response.success is True
    assert state.gate_decision_records[0].action == {"overrides": []}
    assert state.annotation_state.model_dump()["cluster_annotations"] == before[
        "cluster_annotations"
    ]


def test_numeric_cluster_id_does_not_match_string_cluster_id():
    state = _state()
    before = state.annotation_state.model_dump()
    apply_annotation_confirmation(
        state,
        [{"cluster_id": 0, "user_override": "Coerced"}],
        actor="user",
        decision_id=gate_decision_id(state, "annotation"),
    )
    assert state.annotation_state.cluster_annotations[0].user_override == before[
        "cluster_annotations"
    ][0]["user_override"]
    assert state.annotation_state.cluster_annotations[0].user_confirmed is False
    assert state.gate_decision_records[0].action == {"overrides": []}


def test_timer_accepts_pi_labels_without_touching_cluster_flags():
    state = _state()
    decision_id = gate_decision_id(state, "annotation")
    record = apply_annotation_confirmation(
        state, [], actor="timer", decision_id=decision_id,
    )
    assert record.actor == "timer"
    assert record.action == {"accepted": "pi_labels"}
    assert state.annotation_state.confirmed is True
    assert state.annotation_state.pending is False
    assert all(not ca.user_confirmed for ca in state.annotation_state.cluster_annotations)
    assert all(ca.user_override is None for ca in state.annotation_state.cluster_annotations)
    assert state.annotation_record.auto_confirmed is True


@pytest.mark.asyncio
async def test_real_callback_timeout_records_timer(monkeypatch):
    from backend.workflow import annotation
    from backend.workflow.annotation_parts import callback
    from backend.services.report import stage_reviews
    from backend.agents.bioinformatics import annotation_preview

    state = _state()
    # The legacy annotation wait now reads the published deadline
    # (``wait_for_gate_presentation_or_pause``); an immediately expired
    # presentation exercises the timeout path instead of parking for the
    # default 300 s round wait.
    state.round_wait_seconds = 0
    wf = annotation.AnnotationMixin()
    wf.session_id = state.id
    wf.pi_agent = SimpleNamespace(
        review_cluster_annotations=AsyncMock(return_value={}),
    )
    wf.bioinformatics_agent = SimpleNamespace(
        compute_cluster_group_proportions=AsyncMock(return_value={
            "group_labels": [], "dimension": "group",
        }),
        sandbox=object(),
        code_history=[],
    )
    annotations = {"0": {"cell_type": "T cell", "key_markers": ["M1"]}}
    wf._run_annotation_validation_round = AsyncMock(
        return_value=(annotations, {}),
    )
    wf._build_annotation_context_report = lambda *args, **kwargs: ""
    wf._build_and_save_detailed_segment = AsyncMock()
    wf._current_graph_state = {}
    wf._annotation_event = asyncio.Event()
    wf._supplementary_queue = deque()
    wf._send_message = AsyncMock()
    wf._send_state_sync = AsyncMock()
    wf._set_status = lambda st, status: setattr(st, "status", status)
    monkeypatch.setattr(stage_reviews, "build_stage_review", AsyncMock(return_value=None))
    monkeypatch.setattr(
        annotation_preview, "render_candidate_annotation_preview",
        AsyncMock(return_value={"image": None, "note": ""}),
    )
    callback.bind_facade(annotation)
    monkeypatch.setattr(callback, "_capture_annotation_snapshot", AsyncMock())
    await callback.review_and_confirm_annotations(
        wf,
        {"state": state, "result": {}, "annotations": annotations},
        {"0": ["M1"]},
        "",
        "",
        annotation_source={"adata_var": "chosen", "cluster_key": "groups", "partition_digest": "test-partition"},
    )
    record = state.gate_decision_records[0]
    assert record.actor == "timer"
    assert record.action == {"accepted": "pi_labels"}
    assert state.annotation_state.confirmed is True
    assert state.annotation_record.auto_confirmed is True
    assert state.annotation_record.decision_id == record.id


def test_annotation_stop_is_record_only(monkeypatch):
    from backend.routes.lifecycle_parts import run_resume

    state = _state()
    before = state.annotation_state.model_dump()
    run_resume._record_stop_decision(
        state, "annotation", {"reason": "stop_and_summarize"},
    )
    assert state.annotation_state.model_dump() == before
    assert state.annotation_record is None
    record = state.gate_decision_records[0]
    assert record.actor == "user"
    assert record.action == {"reason": "stop_and_summarize"}
    assert gate_context(state, "annotation")["stop_recorded"] is True


@pytest.mark.asyncio
async def test_no_wait_timer_after_early_route_records_distinct_actions(
    monkeypatch,
):
    from backend.routes import interaction
    from backend.routes import _helpers
    from backend.workflow import annotation
    from backend.workflow.annotation_parts import callback
    from backend.services.report import stage_reviews
    from backend.agents.bioinformatics import annotation_preview
    from backend.services.round_snapshots import writer

    state = _state()
    state.round_wait_seconds = 0
    request = SimpleNamespace(state=SimpleNamespace(user_id="owner"))
    workflow = MagicMock()

    async def owner(*args, **kwargs):
        return state

    async def save(session_id, saved_state, *, force):
        assert force is True
        assert saved_state.gate_decision_records
        return True

    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(interaction, "workflows", {"s": workflow})
    monkeypatch.setattr(interaction, "async_save_session", save)
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(_helpers, "send_analysis_json", AsyncMock())

    wf = annotation.AnnotationMixin()
    wf.session_id = state.id
    wf.pi_agent = SimpleNamespace(
        review_cluster_annotations=AsyncMock(return_value={}),
    )
    wf.bioinformatics_agent = SimpleNamespace(
        compute_cluster_group_proportions=AsyncMock(return_value={
            "group_labels": [], "dimension": "group",
        }),
        sandbox=object(),
        code_history=[],
    )
    annotations = {"0": {"cell_type": "T cell", "key_markers": ["M1"]}}
    wf._run_annotation_validation_round = AsyncMock(
        return_value=(annotations, {}),
    )
    wf._build_annotation_context_report = lambda *args, **kwargs: ""
    wf._build_and_save_detailed_segment = AsyncMock()
    wf._current_graph_state = {}
    wf._annotation_event = asyncio.Event()
    wf._supplementary_queue = deque()
    wf._send_message = AsyncMock()
    wf._send_state_sync = AsyncMock()
    wf._set_status = lambda st, status: setattr(st, "status", status)
    monkeypatch.setattr(
        annotation, "wait_with_skip_time", AsyncMock(return_value=False),
    )
    monkeypatch.setattr(stage_reviews, "build_stage_review", AsyncMock(return_value=None))
    monkeypatch.setattr(
        annotation_preview, "render_candidate_annotation_preview",
        AsyncMock(return_value={"image": None, "note": ""}),
    )

    async def capture(*args, **kwargs):
        await interaction.confirm_annotations(
            "s", request,
            AnnotationConfirmation(annotations=[], **_identity(state)),
        )
        return "snap-l2"

    monkeypatch.setattr(writer, "capture_decision_snapshot", capture)
    callback.bind_facade(annotation)
    await callback.review_and_confirm_annotations(
        wf,
        {"state": state, "result": {}, "annotations": annotations},
        {"0": ["M1"]},
        "",
        "",
        annotation_source={"adata_var": "chosen", "cluster_key": "groups", "partition_digest": "test-partition"},
    )

    assert [record.actor for record in state.gate_decision_records] == [
        "user", "timer",
    ]
    assert state.gate_decision_records[0].action == {"overrides": []}
    assert state.gate_decision_records[1].action == {"accepted": "pi_labels"}
    assert all(
        record.snapshot_id == "snap-l2"
        for record in state.gate_decision_records
    )
    assert state.annotation_state.confirmed is True
    assert state.annotation_record.auto_confirmed is True
    assert state.annotation_record.decision_id == state.gate_decision_records[-1].id


@pytest.mark.asyncio
async def test_route_confirmation_during_capture_attaches_snapshot(monkeypatch):
    from backend.routes import interaction
    from backend.routes import _helpers
    from backend.workflow.annotation_parts import callback
    from backend.services.round_snapshots import writer

    state = _state()
    request = SimpleNamespace(state=SimpleNamespace(user_id="owner"))
    workflow = MagicMock()

    async def owner(*args, **kwargs):
        return state

    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(interaction, "workflows", {"s": workflow})
    monkeypatch.setattr(interaction, "async_save_session", AsyncMock(return_value=True))
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(_helpers, "send_analysis_json", AsyncMock())

    async def capture(*args, **kwargs):
        await interaction.confirm_annotations(
            "s", request,
            AnnotationConfirmation(annotations=[], **_identity(state)),
        )
        return "snap-during-capture"

    monkeypatch.setattr(writer, "capture_decision_snapshot", capture)

    class _CaptureWorkflow:
        _current_graph_state = {}
        bioinformatics_agent = None

    await callback._capture_annotation_snapshot(_CaptureWorkflow(), state)
    assert state.gate_decision_records[0].snapshot_id == "snap-during-capture"


def test_snapshot_written_while_capture_awaits_is_attached():
    state = _state()
    decision_id = gate_decision_id(state, "annotation")
    record = apply_annotation_confirmation(
        state, [], actor="user", decision_id=decision_id,
    )
    assert record.snapshot_id is None
    instance_id = gate_context(state, "annotation")["instance_id"]
    from backend.services.gate_decisions import mark_gate_context

    mark_gate_context(
        state, "annotation", instance_id=instance_id, snapshot_id="snap-route",
    )
    assert record.snapshot_id == "snap-route"


def _tiered_no_cycles_state():
    state = _state()
    state.research_mandate = ResearchMandate(
        objective="x", autonomy="tiered",
        budget=RunBudget(max_additional_cycles=0),
    )
    state.annotation_state = AnnotationConfirmationState(
        cluster_annotations=[
            ClusterAnnotation(
                cluster_id="0", cell_type="T cell", confidence="high",
            ),
        ],
        annotation_source={"partition_digest": "digest"},
        validation_status="completed",
        pending=True,
    )
    return state


@pytest.mark.asyncio
async def test_callback_supplementary_budget_refusal_returns_to_gate(monkeypatch):
    from backend.workflow import annotation
    from backend.workflow.annotation_parts import callback
    from backend.services.report import stage_reviews
    from backend.agents.bioinformatics import annotation_preview

    state = _tiered_no_cycles_state()
    decision = GateDecision(
        gate="annotation",
        outcome="decide",
        action={
            "action": "supplementary",
            "request_text": "Re-run annotation with more markers.",
        },
        rationale="labels need more evidence",
    )
    wf = annotation.AnnotationMixin()
    wf.session_id = state.id
    wf.pi_agent = SimpleNamespace(
        review_cluster_annotations=AsyncMock(return_value=decision),
    )
    wf.bioinformatics_agent = SimpleNamespace(
        compute_cluster_group_proportions=AsyncMock(return_value={
            "group_labels": [], "dimension": "group",
        }),
        sandbox=object(),
        code_history=[],
    )
    annotations = {
        "0": {
            "cell_type": "T cell",
            "key_markers": ["M1"],
            "confidence": "high",
        },
    }
    wf._run_annotation_validation_round = AsyncMock(
        return_value=(annotations, {}),
    )
    wf._build_annotation_context_report = lambda *args, **kwargs: ""
    wf._build_and_save_detailed_segment = AsyncMock()
    wf._current_graph_state = {}
    wf._annotation_event = asyncio.Event()
    wf._continue_event = asyncio.Event()
    wf._pause_transition_event = asyncio.Event()
    wf._supplementary_queue = deque()
    wf._send_message = AsyncMock()
    wf._send_state_sync = AsyncMock()
    wf._set_status = lambda st, status: setattr(st, "status", status)
    monkeypatch.setattr(
        stage_reviews, "build_stage_review", AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        annotation_preview, "render_candidate_annotation_preview",
        AsyncMock(return_value={"image": None, "note": ""}),
    )
    callback.bind_facade(annotation)
    monkeypatch.setattr(callback, "_capture_annotation_snapshot", AsyncMock())
    task = asyncio.create_task(callback.review_and_confirm_annotations(
        wf,
        {"state": state, "result": {}, "annotations": annotations},
        {"0": ["M1"]},
        "",
        "",
        annotation_source={
            "adata_var": "chosen",
            "cluster_key": "groups",
            "partition_digest": "digest",
        },
    ))
    for _ in range(100):
        await asyncio.sleep(0)
        if state.escalations:
            break
    assert state.escalations, "budget refusal must ask the original gate"
    row = state.escalations[0]
    assert row.category == "hard"
    assert row.hard_trigger == "supplementary_cycle_budget_exhausted"
    summary = row.result_summary or {}
    assert summary.get("budget_blocked") == "supplementary_cycle_budget_exhausted"
    assert summary.get("return_to_gate") is True
    assert state.status == TaskStatus.WAITING_ANNOTATION
    assert state.gate_decision_records == []
    assert state.round_loop.supplementary_charges == []
    assert not (state.sandbox_state or {}).get("supplementary_requests_v1")
    assert any(
        call.args and call.args[0] == "status"
        for call in wf._send_message.await_args_list
    )
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
