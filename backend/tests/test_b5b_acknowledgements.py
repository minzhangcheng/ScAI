"""Production question, confirmation and persisted research-mandate evidence."""
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.models.api_requests import AnnotationConfirmation, EscalationAnswerRequest
from backend.models.schemas import (
    AnalysisState, ClusterAnnotation, EscalationQuestion, ResearchMandate, SampleCountRecord,
)
from backend.routes import _helpers, interaction
from backend.services.escalations import enqueue_escalation
from backend.services.gate_decisions import bind_gate_mandate, publish_gate_presentation
from backend.services.research_mandate import blocking_reasons, evaluate_predecision_triggers
from backend.tests.test_gate_decisions_annotation import _state
from backend.workflow.annotation_parts.callback import _annotation_gate_action
from backend.workflow.gate_protocol import publish_gate_question


def _with_risks():
    state = _state()
    state.annotation_state.annotation_source = {"partition_digest": "partition-A"}
    state.annotation_state.validation_status = "completed"
    state.detected_sample_counts = [SampleCountRecord(
        group_id="g", section="sequencing", data_type="counts", detected_count=2,
        declared_count=3, conflicts=True, evidence="S1, S2",
    )]
    return state


def _codes(state, gate="annotation"):
    trigger = evaluate_predecision_triggers(state, gate, state.research_mandate)
    return {r["code"] for r in (trigger or {}).get("reasons") or []}


@pytest.mark.asyncio
@pytest.mark.parametrize("structured", [False, True])
async def test_public_user_confirmation_survives_reload_and_binds_full_inputs(monkeypatch, structured):
    state = _with_risks()
    state.annotation_state.cluster_annotations.extend(
        ClusterAnnotation(cluster_id=str(n), cell_type="T", confidence="low") for n in range(3, 30)
    )
    wf = MagicMock()
    wf._send_state_sync = AsyncMock()
    wf._send_message = AsyncMock()
    saved = []
    async def save(session_id, saved_state, *, force):
        saved.append(saved_state.model_dump_json())
        return True
    monkeypatch.setattr(interaction, "require_session_ownership", AsyncMock(return_value=state))
    monkeypatch.setattr(interaction, "workflows", {state.id: wf})
    monkeypatch.setattr(interaction, "async_save_session", save)
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(_helpers, "send_analysis_json", AsyncMock())
    request = SimpleNamespace(state=SimpleNamespace(user_id="owner"))
    if structured:
        state.research_mandate = ResearchMandate(autonomy="manual")
        bind_gate_mandate(state, "annotation", mandate=state.research_mandate)
        reply = await _annotation_gate_action(wf, state)
        row = enqueue_escalation(state, reply["row"])
        await publish_gate_question(wf, state, "annotation", row)
        assert row.presented_acknowledgements.keys() == _codes(state)
        first_metrics = state.to_api_dict()["annotation_gate_metrics"]
        assert first_metrics["evaluated"] == first_metrics["triggered"] == 1
        assert first_metrics["low_confidence_trigger_rate"] == first_metrics["trigger_rate"] == 1
        await _annotation_gate_action(wf, state)
        assert state.annotation_gate_metrics["evaluated"] == 1
        index = next(i for i, o in enumerate(row.question.options) if o.action.get("action") == "confirm")
        await interaction.answer_escalation(state.id, row.id, request, EscalationAnswerRequest(
            option_index=index, expected_gate_instance_id=row.gate_instance_id,
            expected_question_revision=row.question_revision, origin="user", hard_wait_confirmed=True,
            client_request_id="manual-confirm",
        ))
    else:
        trigger = evaluate_predecision_triggers(state, "annotation", state.research_mandate)
        context = publish_gate_presentation(state, "annotation", wait_seconds=-1, hard_wait=True, trigger=trigger)
        await interaction.confirm_annotations(state.id, request, AnnotationConfirmation(
            annotations=[], gate_instance_id=context["instance_id"], presentation_revision=context["presentation_revision"],
            origin="user", hard_wait_confirmed=True,
        ))
    reloaded = AnalysisState.model_validate_json(saved[-1])
    assert reloaded.gate_decision_records[-1].acknowledgement_digests.keys() == {"sample_count_conflict", "annotation_low_confidence"}
    assert _codes(reloaded) == set()
    assert _codes(reloaded, "direction") == set()
    from backend.models.schemas import DataFile
    reloaded.data_files.append(DataFile(filename="added", file_path="/data/added", section="sequencing", data_type="counts"))
    assert _codes(reloaded, "direction") == {"sample_count_conflict"}
    reloaded.data_files.clear()
    for actor in ["timer", "co_pi"]:
        reloaded.gate_decision_records[-1].actor = actor
        assert _codes(reloaded) == {"sample_count_conflict", "annotation_low_confidence"}
    reloaded.gate_decision_records[-1].actor = "user"
    reloaded.gate_decision_records[-1].reversed_by = "replacement"
    assert _codes(reloaded) == {"sample_count_conflict", "annotation_low_confidence"}
    reloaded.gate_decision_records[-1].reversed_by = None
    reloaded.restore_branch_id = "independent"
    assert _codes(reloaded) == {"sample_count_conflict", "annotation_low_confidence"}
    reloaded.restore_branch_id = None
    reloaded.detected_sample_counts[0].evidence = "S1, S3"
    assert _codes(reloaded, "direction") == {"sample_count_conflict"}
    reloaded.annotation_state.cluster_annotations[-1].cluster_id = "different-outside-display"
    assert "annotation_low_confidence" in _codes(reloaded)
    reloaded.annotation_state.cluster_annotations[-1].cluster_id = "29"
    reloaded.annotation_state.validation_status = "partial"
    assert {"annotation_validation_failed", "annotation_low_confidence"} <= _codes(reloaded)
    reloaded.annotation_state.annotation_source = {}
    assert "annotation_partition_unverified" in _codes(reloaded)


def test_citations_merge_and_revalidate_all_sources():
    state = _with_risks()
    state.research_mandate = ResearchMandate(red_lines=[{"id": "a", "text": "Preserve design"}])
    question = EscalationQuestion(text="Proceed?", options=[{"label": "Continue"}],
        cited_red_lines=["a", "unknown"], cited_objective_id="unknown-goal",
        why_asking="[ red_line : a ] [red_line: missing] [objective: objective]")
    reasons = blocking_reasons(state, {"question": question, "context": "mid_batch"})
    assert {r["detail"] for r in reasons if r["code"] == "unknown_authority_reference"} == {
        "Unknown authority reference: unknown", "Unknown authority reference: missing",
        "Unknown authority reference: objective:unknown-goal",
    }
    assert any(r["code"] == "authority_reference" and "[red_line:a]" in r["detail"]
               and "[objective:objective]" in r["detail"] for r in reasons)


@pytest.mark.asyncio
async def test_annotation_measurement_includes_evaluated_gates_without_annotation_risk():
    from backend.services.gate_decisions import begin_gate_context
    state = _with_risks()
    state.research_mandate = ResearchMandate(autonomy="manual")
    bind_gate_mandate(state, "annotation", mandate=state.research_mandate)
    workflow = MagicMock()
    await _annotation_gate_action(workflow, state)
    state.annotation_state.cluster_annotations[1].confidence = "high"
    begin_gate_context(state, "annotation", round_number=2, stage="exploration")
    bind_gate_mandate(state, "annotation", mandate=state.research_mandate)
    await _annotation_gate_action(workflow, state)
    # This second host evaluation still escalates for the sample-count conflict.
    assert state.to_api_dict()["annotation_gate_metrics"] == {
        "evaluated": 2, "triggered": 1, "trigger_rate": 0.5,
        "low_confidence_triggered": 1, "low_confidence_trigger_rate": 0.5,
    }
