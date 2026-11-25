"""Phase 1 mandate, gate-action, and escalation service boundaries."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.models.schemas import (
    AnalysisPhase,
    AnalysisState,
    ClusterAnnotation,
    AnnotationConfirmationState,
    DirectionSelectionRecord,
    EscalationOption,
    EscalationQuestion,
    EscalationRequest,
    ResearchMandate,
    TaskStatus,
)
from backend.constants import GATE_ANNOTATION_CONFIRMATION
from backend.services.adata_checkpoints.reconcile import scrub_runtime_dependent_state
from backend.services.escalations import (
    answer_digest,
    build_safe_escalation,
    enqueue_escalation,
    escalation_from_question,
    open_escalation,
    promote_queued_escalation,
    rebuild_restored_gate_escalation,
    timer_action_for_gate,
    withdraw_escalations,
)
from backend.services.gate_actions import (
    GateActionError,
    apply_gate_action,
    validate_gate_action,
)
from backend.services.gate_decisions import (
    begin_gate_context,
    bind_gate_mandate,
    co_pi_decision_id,
    effective_gate_mandate,
    gate_context,
    gate_decision_id,
    record_gate_decision,
)
from backend.services.research_mandate import (
    annotation_risk_details,
    classify_escalation,
    evaluate_predecision_triggers,
    sample_count_conflict_details,
)


def _state(**kwargs):
    return AnalysisState(user_id="owner", **kwargs)


def _annotation_state():
    return AnnotationConfirmationState(
        cluster_annotations=[
            ClusterAnnotation(cluster_id="0", cell_type="T cell", confidence="low"),
            ClusterAnnotation(cluster_id="1", cell_type="B cell", confidence="high"),
        ],
        annotation_source={"partition_digest": "digest"},
        validation_status="completed",
    )


def test_mandate_defaults_and_objective_backfill():
    state = _state(initial_instruction="Study X")
    assert state.research_mandate.autonomy == "legacy"
    assert state.research_mandate.objective == "Study X"
    assert state.to_api_dict()["research_mandate"]["version"] == 1


def test_full_mandate_snapshot_is_frozen_on_gate_instance():
    state = _state(initial_instruction="old")
    state.research_mandate = ResearchMandate(
        version=4,
        objective="old",
        red_lines=[{"id": "r1", "text": "no merge"}],
        autonomy="tiered",
        soft_escalation_timeout_seconds=5,
    )
    begin_gate_context(state, "direction", round_number=1, stage="exploration")
    bind_gate_mandate(state, "direction")
    state.research_mandate = ResearchMandate(
        version=9, objective="new", autonomy="legacy",
    )
    captured = effective_gate_mandate(state, "direction")
    assert captured.version == 4
    assert captured.objective == "old"
    assert captured.autonomy == "tiered"
    assert gate_context(state, "direction")["mode"] == "tiered"


def test_co_pi_id_reuses_same_action_and_rejects_changed_nonlegacy():
    state = _state(initial_instruction="x")
    state.research_mandate = ResearchMandate(
        objective="x", autonomy="tiered",
    )
    begin_gate_context(state, "direction", round_number=1, stage="exploration")
    bind_gate_mandate(state, "direction")
    action = {"action": "select", "selections": [{"direction": "A", "notes": ""}]}
    first = co_pi_decision_id(
        state, "direction", action, round_number=1, stage="exploration",
    )
    record_gate_decision(
        state, gate="direction", actor="co_pi", action=action,
        decision_id=first, round_number=1, stage="exploration",
    )
    assert co_pi_decision_id(
        state, "direction", action, round_number=1, stage="exploration",
    ) == first
    with pytest.raises(ValueError):
        co_pi_decision_id(
            state, "direction",
            {"action": "select", "selections": []},
            round_number=1, stage="exploration",
        )


def test_annotation_risk_uses_exact_fields_only():
    state = _state()
    state.annotation_state = _annotation_state()
    details = annotation_risk_details(state)
    assert any("low-confidence" in item for item in details)
    state.annotation_state.cluster_annotations[0].confidence = "medium"
    assert annotation_risk_details(state) == []
    state.annotation_state.validation_status = "partial"
    assert any("partial" in item for item in annotation_risk_details(state))


def test_sample_count_conflict_is_all_gates_and_annotation_blocked():
    state = _state()
    state.detected_sample_counts = [
        SimpleNamespace(
            group_id="g1", group_name="G1", section="sequencing",
            data_type="scRNA-seq", detected_count=2, declared_count=3,
            conflicts=True,
        )
    ]
    state.annotation_state = None
    for gate in (
        "plan_review", "annotation", "direction",
        "round_acceptance", "integration",
    ):
        trigger = evaluate_predecision_triggers(
            state, gate, ResearchMandate(objective="x"),
        )
        assert trigger is not None
        assert trigger["code"] in {"sample_count_conflict", "annotation_risk"}
    assert sample_count_conflict_details(state)


def test_safe_question_preserves_full_multi_direction_recommendation():
    state = _state(current_round=1, analysis_phase=AnalysisPhase.INNOVATION)
    state.exploration_report = SimpleNamespace(
        research_direction_candidates=[
            {"direction": "A"}, {"direction": "B"},
        ],
    )
    state.research_mandate = ResearchMandate(
        objective="x", autonomy="tiered",
        soft_escalation_timeout_seconds=5,
    )
    begin_gate_context(state, "direction", round_number=1, stage="exploration")
    bind_gate_mandate(state, "direction")
    recommendation = {
        "action": "select",
        "selections": [
            {"direction": "A", "notes": "a"},
            {"direction": "B", "notes": "b"},
        ],
        "decision_outcome": "selected",
    }
    row = build_safe_escalation(
        state, "direction", reason="multi",
        recommendation=recommendation,
        mandate=state.research_mandate,
        context=gate_context(state, "direction"),
    )
    recommended = row.question.options[row.question.recommended]
    assert recommended.action == recommendation
    assert row.deadline_at is not None
    assert timer_action_for_gate(
        "direction", recommended.action,
    ) == recommendation


def test_trigger_precedence_keeps_every_matched_detail():
    state = _state()
    state.annotation_state = _annotation_state()
    state.detected_sample_counts = [
        SimpleNamespace(
            group_id="g1", group_name="G1", section="sequencing",
            data_type="scRNA-seq", detected_count=2, declared_count=3,
            conflicts=True,
        )
    ]
    trigger = evaluate_predecision_triggers(
        state, "annotation",
        ResearchMandate(
            objective="x", reserved_decisions=["annotation"],
        ),
    )
    assert trigger["code"] == "reserved_decision"
    joined = " ".join(trigger["all_details"])
    assert "reserved decision" in joined
    assert "low-confidence" in joined
    assert "sample-count conflict" in joined


def test_authority_citation_and_unknown_reference():
    mandate = ResearchMandate(
        objective="x", red_lines=[{"id": "r1", "text": "no merge"}],
    )
    classified = classify_escalation(
        mandate, "This touches [red_line:r1] and [objective:objective].",
        proposed_category="judgement",
    )
    assert classified["category"] == "authority"
    assert classified["cited_red_lines"] == ["r1"]
    assert classified["cited_objective_id"] == "objective"
    unknown = classify_escalation(
        mandate, "Cite [red_line:missing].", proposed_category="judgement",
    )
    assert unknown["category"] == "judgement"
    assert unknown["unknown_authority_reference"] is True


def test_gate_actions_annotation_and_direction_apply():
    state = _state(current_round=1)
    state.annotation_state = _annotation_state()
    begin_gate_context(state, "annotation", round_number=1, stage="exploration")
    bind_gate_mandate(state, "annotation")
    result = apply_gate_action(
        state, "annotation",
        {"action": "confirm", "overrides": [{"cluster_id": "0", "user_override": "T"}]},
        actor="user", decision_id=gate_decision_id(state, "annotation", "user"),
    )
    assert result.applied and result.record.actor == "user"
    assert state.annotation_state.cluster_annotations[0].user_confirmed is True
    assert state.annotation_record.auto_confirmed is False

    state = _state(
        current_round=1, analysis_phase=AnalysisPhase.INNOVATION,
    )
    state.exploration_report = SimpleNamespace(
        research_direction_candidates=[{"direction": "A", "notes": ""}],
        direction_literature_evidence=[],
    )
    begin_gate_context(state, "direction", round_number=1, stage="exploration")
    bind_gate_mandate(state, "direction")
    result = apply_gate_action(
        state, "direction",
        {"action": "select", "selections": [
            {"direction": "A", "notes": "", "is_custom": False},
        ], "decision_outcome": "selected"},
        actor="co_pi", decision_id=gate_decision_id(state, "direction", "co_pi"),
    )
    assert result.record.actor == "co_pi"
    assert state.directions_queue == [
        {"direction": "A", "notes": "", "is_custom": False},
    ]
    assert state.pending_human_input is None
    assert state.direction_selection_records[-1].event_type == "pi_decide"


def test_validate_gate_action_rejects_actor_mismatch():
    state = _state()
    with pytest.raises(GateActionError):
        validate_gate_action(
            state, "annotation", {"action": "accept_pi_labels"}, actor="user",
        )
    with pytest.raises(GateActionError):
        validate_gate_action(
            state, "plan_review", {"action": "modify", "user_input": "x"},
            actor="co_pi",
        )


def _row(state, gate="direction", status=None):
    question = EscalationQuestion(
        text="Pick",
        options=[
            EscalationOption(label="A", action={"action": "select", "selections": []}),
            EscalationOption(label="Retry", action={"action": "let_pi_decide"}),
        ],
        recommended=0,
    )
    row = EscalationRequest(
        gate=gate, question=question, mode="manual",
        mandate_snapshot=ResearchMandate(objective="x", autonomy="manual"),
    )
    if status is not None:
        row.status = status
    return row


def test_escalation_queue_and_withdraw():
    state = _state()
    begin_gate_context(state, "direction", round_number=1, stage="exploration")
    first = _row(state)
    first.gate_instance_id = gate_context(state, "direction")["instance_id"]
    enqueue_escalation(state, first)
    begin_gate_context(
        state, "round_acceptance", round_number=1, stage="innovation",
    )
    second = _row(state, gate="round_acceptance")
    second.gate_instance_id = gate_context(
        state, "round_acceptance",
    )["instance_id"]
    enqueue_escalation(state, second)
    assert open_escalation(state) is first
    assert second.status == "queued"
    first.status = "answered"
    assert promote_queued_escalation(
        state, "round_acceptance", second.gate_instance_id,
    ) is second
    assert withdraw_escalations(state) == 2
    assert second.status == "withdrawn"
    assert first.resolution_phase == "consumed"


@pytest.mark.parametrize(
    "recommended, timed",
    [("omitted", False), (None, False), (0, True)],
)
def test_escalation_timer_requires_a_listed_recommendation(recommended, timed):
    state = _state(
        current_round=1, analysis_phase=AnalysisPhase.INNOVATION,
    )
    state.research_mandate = ResearchMandate(
        objective="x", autonomy="tiered",
        soft_escalation_timeout_seconds=5,
    )
    state.exploration_report = SimpleNamespace(
        research_direction_candidates=[{"direction": "A"}],
    )
    begin_gate_context(state, "direction", round_number=1, stage="exploration")
    bind_gate_mandate(state, "direction")
    extra = {} if recommended == "omitted" else {"recommended": recommended}
    question = EscalationQuestion(
        text="Choose",
        options=[
            EscalationOption(
                label="A",
                action={"action": "select", "selections": [
                    {"direction": "A", "notes": ""},
                ]},
            ),
            EscalationOption(
                label="None",
                action={"action": "select", "selections": [],
                        "decision_outcome": "none_selected"},
            ),
        ],
        **extra,
    )
    if not timed:
        # An omitted recommendation is not an implied index 0; only an
        # explicit in-range recommendation may arm the judgement timer.
        assert question.recommended is None
    row = escalation_from_question(
        state, "direction", question,
        mandate=state.research_mandate,
        context=gate_context(state, "direction"),
        recommendation={"action": "let_pi_decide"},
    )
    assert row is not None
    assert (row.deadline_at is not None) is timed
    assert (row.soft_timeout_seconds == 5) is timed


def test_escalation_model_question_requires_two_valid_options():
    state = _state(
        current_round=1, analysis_phase=AnalysisPhase.INNOVATION,
    )
    state.exploration_report = SimpleNamespace(
        research_direction_candidates=[{"direction": "A"}],
    )
    begin_gate_context(state, "direction", round_number=1, stage="exploration")
    bind_gate_mandate(state, "direction")
    context = gate_context(state, "direction")
    question = EscalationQuestion(
        text="Choose",
        options=[
            EscalationOption(
                label="Valid",
                action={"action": "select", "selections": [
                    {"direction": "A", "notes": ""},
                ]},
            ),
            EscalationOption(label="Invalid", action={"action": "bogus"}),
        ],
    )
    assert escalation_from_question(
        state, "direction", question,
        mandate=effective_gate_mandate(state, "direction"),
        context=context,
    ) is None


def test_results_scrub_drops_open_escalation_and_context():
    state = _state(status=TaskStatus.WAITING_INPUT)
    begin_gate_context(state, "direction", round_number=1, stage="exploration")
    bind_gate_mandate(state, "direction")
    row = _row(state)
    row.gate_instance_id = gate_context(state, "direction")["instance_id"]
    enqueue_escalation(state, row)
    resolved = _row(state, gate="annotation")
    resolved.gate_instance_id = "old"
    resolved.status = "answered"
    state.escalations.append(resolved)

    scrubbed = scrub_runtime_dependent_state(state.model_dump(mode="json"))
    assert [item["id"] for item in scrubbed["escalations"]] == [resolved.id]
    assert "direction" not in scrubbed["pending_gate_context"]
    assert "_active" not in scrubbed["pending_gate_context"]
    assert scrubbed["status"] == "paused"


def test_annotation_recommendation_timer_never_applies_user_overrides():
    state = _state(current_round=1)
    state.annotation_state = _annotation_state()
    state.research_mandate = ResearchMandate(
        objective="x", autonomy="tiered",
        soft_escalation_timeout_seconds=0,
    )
    begin_gate_context(state, "annotation", round_number=1, stage="exploration")
    bind_gate_mandate(state, "annotation")
    row = build_safe_escalation(
        state, "annotation", reason="annotation_policy",
        recommendation={"action": "accept_pi_labels"},
        mandate=state.research_mandate,
        context=gate_context(state, "annotation"),
    )
    assert row.question.options[row.question.recommended].action == {
        "action": "confirm", "overrides": [],
    }
    assert row.deadline_at is not None
    assert timer_action_for_gate(
        "annotation", row.question.options[row.question.recommended].action,
    ) == {"action": "accept_pi_labels"}
    assert timer_action_for_gate(
        "annotation",
        {"action": "confirm", "overrides": [
            {"cluster_id": "0", "user_override": "B"},
        ]},
    ) == {"action": "confirm", "overrides": [
        {"cluster_id": "0", "user_override": "B"},
    ]}


def test_explicit_empty_mandate_objective_round_trips_without_backfill():
    state = AnalysisState(
        user_id="owner", initial_instruction="instruction",
        research_mandate=ResearchMandate(
            version=2, objective="", autonomy="manual",
        ),
    )
    restored = AnalysisState.model_validate(state.model_dump(mode="json"))
    assert restored.research_mandate.objective == ""
    assert restored.research_mandate.version == 2


def test_historical_gate_without_policy_stays_human_controlled():
    from backend.services.gate_decisions import (
        effective_gate_mandate,
        effective_gate_mode,
    )

    state = _state(
        current_round=1, analysis_phase=AnalysisPhase.INNOVATION,
        research_mandate=ResearchMandate(
            objective="edited", autonomy="tiered",
            red_lines=[{"id": "r1", "text": "edited red line"}],
            soft_escalation_timeout_seconds=0,
        ),
    )
    state.exploration_report = SimpleNamespace(
        research_direction_candidates=[{"direction": "A"}],
    )
    begin_gate_context(state, "direction", round_number=1, stage="exploration")
    assert effective_gate_mode(state, "direction") == "manual"
    mandate = effective_gate_mandate(state, "direction")
    assert mandate.autonomy == "manual"
    assert mandate.red_lines == []
    assert mandate.soft_escalation_timeout_seconds == -1
    row = EscalationRequest(
        gate="direction",
        gate_instance_id=gate_context(state, "direction")["instance_id"],
        question=EscalationQuestion(
            text="Q",
            options=[
                EscalationOption(
                    label="A",
                    action={"action": "select", "selections": [
                        {"direction": "A", "notes": ""},
                    ]},
                ),
                EscalationOption(
                    label="None",
                    action={"action": "select", "selections": [],
                            "decision_outcome": "none_selected"},
                ),
            ],
            recommended=0,
        ),
        mode="tiered",
        mandate_snapshot=None,
        deadline_at=datetime.now(timezone.utc) - timedelta(seconds=1),
    )
    from backend.services.escalations import apply_expiry_checks

    assert apply_expiry_checks(state, row) == "missing_mandate_policy"
    assert row.category == "hard"
    assert row.deadline_at is None


def test_restore_keeps_parked_escalation_identity_and_clears_timer():
    state = _state(
        status=TaskStatus.PAUSED,
        current_round=1,
        analysis_phase=AnalysisPhase.EXPLORATION,
        restore_resume_kind="semantic_gate",
        restore_resume_gate=GATE_ANNOTATION_CONFIRMATION,
    )
    state.annotation_state = _annotation_state()
    state.research_mandate = ResearchMandate(
        objective="x", autonomy="manual",
    )
    begin_gate_context(
        state, "annotation", instance_id="restored-instance",
        round_number=1, stage="exploration",
    )
    bind_gate_mandate(state, "annotation")
    row = _row(state, gate="annotation")
    row.gate_instance_id = "restored-instance"
    row.deadline_at = datetime.now(timezone.utc)
    row.soft_timeout_seconds = 60
    enqueue_escalation(state, row)

    rebuild_restored_gate_escalation(state, GATE_ANNOTATION_CONFIRMATION)
    assert open_escalation(state).id == row.id
    assert row.deadline_at is None
    assert row.soft_timeout_seconds is None
    assert gate_context(state, "annotation")["instance_id"] == "restored-instance"
    assert state.public_gate_protocol()["ready"] is True


def test_restore_builds_question_from_captured_mandate():
    state = _state(
        status=TaskStatus.PAUSED,
        current_round=1,
        analysis_phase=AnalysisPhase.EXPLORATION,
        restore_resume_kind="semantic_gate",
        restore_resume_gate=GATE_ANNOTATION_CONFIRMATION,
    )
    state.annotation_state = _annotation_state()
    state.research_mandate = ResearchMandate(
        objective="new", autonomy="tiered",
    )
    begin_gate_context(
        state, "annotation", instance_id="restored-instance",
        round_number=1, stage="exploration",
    )
    context = bind_gate_mandate(state, "annotation")
    context["mandate_snapshot"] = ResearchMandate(
        version=7, objective="old", autonomy="manual",
    ).model_dump(mode="json")
    context["mode"] = "manual"
    context["mandate_version"] = 7

    rebuild_restored_gate_escalation(state, GATE_ANNOTATION_CONFIRMATION)
    row = open_escalation(state)
    assert row.gate_instance_id == "restored-instance"
    assert row.mode == "manual"
    assert row.mandate_version == 7
    assert row.mandate_snapshot.objective == "old"
    assert row.deadline_at is None


def test_answer_digest_normalizes_structured_and_text():
    a = answer_digest({"action": "approve"})
    b = answer_digest({"action": "approve"})
    assert a == b
    assert answer_digest("  hello   world ") == answer_digest("hello world")
