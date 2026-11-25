"""Direction/integration decisions, delegation, and zero-selection finalize."""
import asyncio
import types
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.constants import PI_DECIDE_SIGNAL
from backend.models.api_requests import (
    DirectionChoice,
    HumanInputRequest,
    IntegrationFinalizeRequest,
)
from backend.models.schemas import (
    AnalysisPhase,
    AnalysisState,
    DirectionSelectionRecord,
    TaskStatus,
)
from backend.services.gate_decisions import (
    begin_gate_context,
    gate_context,
    mark_gate_context,
)
from backend.utils.llm_client import UpstreamExhaustedError
from backend.workflow.integration import IntegrationMixin
from backend.workflow.planning_parts import pi as planning_pi
from backend.workflow.synthesis import SynthesisMixin


def _identity(state):
    from backend.services.gate_decisions import publish_gate_presentation

    gate = (
        "integration"
        if state.analysis_phase == AnalysisPhase.INTEGRATION
        else "direction"
    )
    context = gate_context(state, gate)
    if context.get("presentation_revision") is None:
        publish_gate_presentation(state, gate, wait_seconds=-1)
        context = gate_context(state, gate)
    return {
        "origin": "user",
        "gate_instance_id": context.get("instance_id"),
        "presentation_revision": context.get("presentation_revision"),
    }


def _requires_record(saved):
    assert saved.gate_decision_records


class _WaitHarness(SynthesisMixin):
    def __init__(self):
        self.session_id = "s"
        self.config = types.SimpleNamespace(max_rounds=5)
        self._continue_event = asyncio.Event()
        self._supplementary_queue = deque()

    async def _send_state_sync(self, state, change_type, **kwargs):
        return None

    def _set_status(self, state, status):
        state.status = status


def _patch_route(monkeypatch, interaction, state, on_save=None):
    async def owner(*args, **kwargs):
        return state

    async def save(session_id, saved_state, *, force):
        assert force is True
        if on_save is not None:
            on_save(saved_state)
        return True

    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(interaction, "workflows", {"s": MagicMock()})
    monkeypatch.setattr(interaction, "async_save_session", save)
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    from backend.routes import _helpers

    monkeypatch.setattr(_helpers, "send_analysis_json", AsyncMock())


@pytest.mark.asyncio
async def test_user_direction_selection_records(monkeypatch):
    from backend.routes import interaction

    state = AnalysisState(
        plan_format="text",
        user_id="owner", current_round=1,
        analysis_phase=AnalysisPhase.INNOVATION,
        status=TaskStatus.WAITING_INPUT,
    )
    _patch_route(
        monkeypatch, interaction, state,
        on_save=_requires_record,
    )
    await interaction._choose_direction_locked(
        "s", "owner",
        DirectionChoice(**_identity(state), directions=[{"direction": "A", "notes": "go"}]),
    )
    record = state.gate_decision_records[0]
    assert record.gate == "direction"
    assert record.actor == "user"
    assert record.action["selections"][0]["direction"] == "A"
    rec = state.direction_selection_records[-1]
    assert rec.decision_id == record.id
    assert gate_context(state, "direction").get("decision_ids", {}).get(
        "terminal",
    ) is None


@pytest.mark.asyncio
async def test_let_pi_decide_route_marks_context_without_record(monkeypatch):
    from backend.routes import interaction

    state = AnalysisState(
        plan_format="text",
        user_id="owner", current_round=1,
        analysis_phase=AnalysisPhase.INNOVATION,
        status=TaskStatus.WAITING_INPUT,
    )
    _patch_route(monkeypatch, interaction, state)
    await interaction._choose_direction_locked(
        "s", "owner", DirectionChoice(**_identity(state), let_pi_decide=True),
    )
    assert state.gate_decision_records == []
    assert gate_context(state, "direction")["delegated_by"] == "user"


@pytest.mark.asyncio
async def test_integration_finalize_route_records_user(monkeypatch):
    from backend.routes import interaction

    state = AnalysisState(
        plan_format="text",
        user_id="owner", current_round=2, integration_cycle=1,
        analysis_phase=AnalysisPhase.INTEGRATION,
        status=TaskStatus.WAITING_INPUT,
    )
    request = SimpleNamespace(state=SimpleNamespace(user_id="owner"))
    _patch_route(
        monkeypatch, interaction, state, on_save=_requires_record,
    )
    await interaction.finalize_from_integration(
        "s", request, IntegrationFinalizeRequest(**_identity(state)),
    )
    record = state.gate_decision_records[0]
    assert record.gate == "integration"
    assert record.actor == "user"
    assert record.action == {"action": "finalize"}
    rec = state.direction_selection_records[-1]
    assert rec.event_type == "finalize"
    assert rec.decision_id == record.id
    assert gate_context(state, "integration").get("decision_ids", {}).get(
        "terminal",
    ) is None


@pytest.mark.asyncio
async def test_parked_legacy_direction_ignores_mandate_edit_until_next_gate(monkeypatch):
    from backend.routes import interaction
    from backend.models.schemas import ResearchMandate
    from backend.services.gate_decisions import bind_gate_mandate

    state = AnalysisState(
        plan_format="text",
        user_id="owner", current_round=1,
        analysis_phase=AnalysisPhase.INNOVATION,
        status=TaskStatus.WAITING_INPUT,
        research_mandate=ResearchMandate(
            objective="old", autonomy="legacy",
        ),
    )
    begin_gate_context(state, "direction", round_number=1, stage="exploration")
    bind_gate_mandate(state, "direction")
    state.research_mandate = ResearchMandate(
        objective="new", autonomy="tiered",
    )
    _patch_route(monkeypatch, interaction, state, on_save=_requires_record)
    await interaction._choose_direction_locked(
        "s", "owner",
        DirectionChoice(**_identity(state), directions=[{"direction": "A", "notes": ""}]),
    )
    record = state.gate_decision_records[0]
    assert record.actor == "user"
    assert record.mode == "legacy"
    assert record.mandate_version is None
    assert state.directions_queue[0]["direction"] == "A"


def _rec():
    return DirectionSelectionRecord(
        round_number=1, phase="integration", event_type="pi_decide",
        pi_selected=[{"direction": "A", "notes": ""}],
    )


def test_co_pi_selection_uses_matching_delegation():
    state = AnalysisState(plan_format="text", user_id="owner", current_round=2)
    begin_gate_context(
        state, "integration", round_number=1, stage="integration",
        delegated_by="user",
    )
    rec = _rec()
    planning_pi._record_selected_directions(state, rec, "integration")
    record = state.gate_decision_records[0]
    assert record.actor == "co_pi"
    assert record.delegated_by == "user"
    assert record.action == {"pi_selected": [{"direction": "A", "notes": ""}]}
    assert rec.decision_id == record.id


def test_missing_legacy_delegation_stays_none_not_timer():
    state = AnalysisState(plan_format="text", user_id="owner", current_round=2)
    rec = _rec()
    planning_pi._record_selected_directions(state, rec, "integration")
    assert state.gate_decision_records[0].delegated_by is None


def test_timer_delegation_is_recorded():
    state = AnalysisState(plan_format="text", user_id="owner", current_round=2)
    begin_gate_context(
        state, "integration", round_number=1, stage="integration",
        delegated_by="timer",
    )
    rec = _rec()
    planning_pi._record_selected_directions(state, rec, "integration")
    assert state.gate_decision_records[0].delegated_by == "timer"


@pytest.mark.asyncio
async def test_zero_selection_records_finalize_and_preserves_legacy_fields():
    state = AnalysisState(
        plan_format="text",
        user_id="owner", current_round=2, integration_cycle=1,
        analysis_phase=AnalysisPhase.INNOVATION,
        user_chosen_direction=PI_DECIDE_SIGNAL,
        integration_gate_candidates=[{"direction": "A"}],
        pending_human_input=PI_DECIDE_SIGNAL,
    )
    begin_gate_context(
        state, "integration", round_number=1, stage="integration",
        delegated_by="user",
    )
    wf = SimpleNamespace(
        session_id="s",
        pi_agent=SimpleNamespace(
            select_integration_directions=AsyncMock(return_value={
                "selected_directions": [],
                "rejected_directions": [],
                "selection_rationale": "none",
                "decision_outcome": "none_selected",
            }),
        ),
    )
    state_dict = {"analysis_state": state}
    ctx = {
        "analysis_state": state,
        "adjusted_instructions": None,
        "human_guidance": None,
    }
    import backend.workflow.planning as planning_facade

    planning_pi.bind_facade(planning_facade)
    await planning_pi.build_pi_instructions(wf, ctx, state_dict)
    record = state.gate_decision_records[0]
    assert record.action == {"pi_selected": [], "finalize": True}
    assert record.delegated_by == "user"
    assert state.final_report_requested is True
    assert state.user_chosen_direction is None
    assert state.integration_gate_candidates == []


def _bind_planning():
    import backend.workflow.planning as planning_facade

    planning_pi.bind_facade(planning_facade)


def _retry_state():
    state = AnalysisState(
        plan_format="text",
        user_id="owner", current_round=2, integration_cycle=1,
        analysis_phase=AnalysisPhase.INNOVATION,
        user_chosen_direction=PI_DECIDE_SIGNAL,
        integration_gate_candidates=[{"direction": "A"}],
        pending_human_input=PI_DECIDE_SIGNAL,
    )
    begin_gate_context(
        state, "integration", round_number=1, stage="integration",
        delegated_by="user",
    )
    return state


async def _run_retry(selections):
    state = _retry_state()
    wf = SimpleNamespace(
        session_id="s",
        pi_agent=SimpleNamespace(
            select_integration_directions=AsyncMock(side_effect=[
                {
                    "selected_directions": selections[0],
                    "rejected_directions": [],
                    "selection_rationale": "",
                    "decision_outcome": "selected" if selections[0] else "none_selected",
                },
                {
                    "selected_directions": selections[1],
                    "rejected_directions": [],
                    "selection_rationale": "",
                    "decision_outcome": "selected" if selections[1] else "none_selected",
                },
            ]),
            innovation_instruction=AsyncMock(side_effect=[
                UpstreamExhaustedError("timeout", agent_name="pi"),
                {"pathology_tasks": [], "bioinformatics_tasks": [], "biochemistry_tasks": [], "literature_topics": []},
            ]),
        ),
    )
    ctx = {
        "analysis_state": state,
        "adjusted_instructions": None,
        "human_guidance": None,
    }
    _bind_planning()
    with pytest.raises(UpstreamExhaustedError):
        await planning_pi.build_pi_instructions(wf, dict(ctx), {"analysis_state": state})
    await planning_pi.build_pi_instructions(wf, dict(ctx), {"analysis_state": state})
    return state


@pytest.mark.asyncio
async def test_retry_same_co_pi_selection_reuses_one_audit_row():
    state = await _run_retry([[{"direction": "A", "notes": ""}],
                              [{"direction": "A", "notes": ""}]])
    records = [r for r in state.gate_decision_records if r.actor == "co_pi"]
    assert len(records) == 1
    assert [r.decision_id for r in state.direction_selection_records
            if r.event_type == "pi_decide"] == [records[0].id] * 2


@pytest.mark.asyncio
async def test_retry_changed_co_pi_selection_does_not_rewrite_old_row():
    state = await _run_retry([[{"direction": "A", "notes": ""}],
                              [{"direction": "B", "notes": ""}]])
    records = [r for r in state.gate_decision_records if r.actor == "co_pi"]
    assert [r.action["pi_selected"][0]["direction"] for r in records] == ["A", "B"]
    assert len({r.id for r in records}) == 2
    latest_rec = [r for r in state.direction_selection_records
                  if r.event_type == "pi_decide"][-1]
    assert latest_rec.decision_id == records[-1].id
    assert latest_rec.decision_id != records[0].id


@pytest.mark.asyncio
async def test_direction_timeout_then_next_round_pi_records_timer():
    from backend.models.schemas import ExplorationReport

    state = AnalysisState(
        plan_format="text",
        user_id="owner", current_round=1,
        analysis_phase=AnalysisPhase.INNOVATION,
        status=TaskStatus.WAITING_INPUT, round_wait_seconds=0,
    )
    harness = _WaitHarness()
    await harness._wait_for_user_input({"analysis_state": state})
    assert gate_context(state, "direction")["delegated_by"] == "timer"

    state.current_round = 2
    state.exploration_report = ExplorationReport()
    wf = SimpleNamespace(
        session_id="s",
        pi_agent=SimpleNamespace(
            select_best_directions=AsyncMock(return_value={
                "selected_directions": [{"direction": "A", "notes": ""}],
                "rejected_directions": [],
                "selection_rationale": "",
                "decision_outcome": "selected",
            }),
            innovation_instruction=AsyncMock(return_value={
                "pathology_tasks": [], "bioinformatics_tasks": [],
                "biochemistry_tasks": [], "literature_topics": [],
            }),
        ),
    )
    ctx = {"analysis_state": state, "adjusted_instructions": None,
           "human_guidance": None}
    _bind_planning()
    await planning_pi.build_pi_instructions(wf, ctx, {"analysis_state": state})
    record = state.gate_decision_records[0]
    assert record.gate == "direction"
    assert record.delegated_by == "timer"
    assert record.round_number == 1


@pytest.mark.asyncio
async def test_integration_explicit_selection_route_records(monkeypatch):
    from backend.routes import interaction

    state = AnalysisState(
        plan_format="text",
        user_id="owner", current_round=2, integration_cycle=1,
        analysis_phase=AnalysisPhase.INTEGRATION,
        status=TaskStatus.WAITING_INPUT,
        integration_gate_candidates=[{"direction": "A"}],
    )
    _patch_route(
        monkeypatch, interaction, state, on_save=_requires_record,
    )
    await interaction._choose_direction_locked(
        "s", "owner", DirectionChoice(**_identity(state), directions=[{"direction": "A", "notes": ""}]),
    )
    record = state.gate_decision_records[0]
    assert record.gate == "integration"
    assert record.action["selections"][0]["direction"] == "A"
    assert state.direction_selection_records[-1].decision_id == record.id


@pytest.mark.asyncio
async def test_integration_let_pi_route_then_pi_records_user_delegation(monkeypatch):
    from backend.routes import interaction

    state = AnalysisState(
        plan_format="text",
        user_id="owner", current_round=2, integration_cycle=1,
        analysis_phase=AnalysisPhase.INTEGRATION,
        status=TaskStatus.WAITING_INPUT,
        integration_gate_candidates=[{"direction": "A"}],
    )
    _patch_route(monkeypatch, interaction, state)
    await interaction._choose_direction_locked(
        "s", "owner", DirectionChoice(**_identity(state), let_pi_decide=True),
    )
    assert state.gate_decision_records == []
    wf = SimpleNamespace(
        session_id="s",
        pi_agent=SimpleNamespace(
            select_integration_directions=AsyncMock(return_value={
                "selected_directions": [{"direction": "A", "notes": ""}],
                "rejected_directions": [],
                "selection_rationale": "",
                "decision_outcome": "selected",
            }),
            innovation_instruction=AsyncMock(return_value={
                "pathology_tasks": [], "bioinformatics_tasks": [],
                "biochemistry_tasks": [], "literature_topics": [],
            }),
        ),
    )
    ctx = {"analysis_state": state, "adjusted_instructions": None,
           "human_guidance": None}
    _bind_planning()
    await planning_pi.build_pi_instructions(wf, ctx, {"analysis_state": state})
    record = state.gate_decision_records[0]
    assert record.actor == "co_pi"
    assert record.delegated_by == "user"


@pytest.mark.asyncio
async def test_human_input_generic_continue_records_user_delegation(monkeypatch):
    from backend.routes import interaction
    from backend.routes import _helpers

    state = AnalysisState(
        plan_format="text",
        user_id="owner", current_round=2, integration_cycle=1,
        analysis_phase=AnalysisPhase.INTEGRATION,
        status=TaskStatus.WAITING_INPUT,
        integration_gate_candidates=[{"direction": "A"}],
        round_wait_seconds=-1,
    )
    workflow = MagicMock()
    _patch_route(monkeypatch, interaction, state)
    interaction.workflows = {"s": workflow}
    monkeypatch.setattr(interaction, "send_analysis_json", AsyncMock())
    await interaction.send_human_input(
        "s", SimpleNamespace(state=SimpleNamespace(user_id="owner")),
        HumanInputRequest(message="continue"),
    )

    harness = _WaitHarness()
    harness._continue_event.set()
    await harness._wait_for_user_input({"analysis_state": state})
    assert gate_context(state, "integration")["delegated_by"] == "user"

    wf = SimpleNamespace(
        session_id="s",
        pi_agent=SimpleNamespace(
            select_integration_directions=AsyncMock(return_value={
                "selected_directions": [{"direction": "A", "notes": ""}],
                "rejected_directions": [],
                "selection_rationale": "",
                "decision_outcome": "selected",
            }),
            innovation_instruction=AsyncMock(return_value={
                "pathology_tasks": [], "bioinformatics_tasks": [],
                "biochemistry_tasks": [], "literature_topics": [],
            }),
        ),
    )
    state.current_round = 3
    ctx = {"analysis_state": state, "adjusted_instructions": None,
           "human_guidance": None}
    _bind_planning()
    await planning_pi.build_pi_instructions(wf, ctx, {"analysis_state": state})
    record = state.gate_decision_records[0]
    assert record.actor == "co_pi"
    assert record.delegated_by == "user"


class _IntegrationHarness(IntegrationMixin):
    def __init__(self):
        self.session_id = "s"
        self._continue_event = asyncio.Event()
        self.seen_context = []

    async def _send_message(self, kind, content, agent=None):
        if kind == "integration_gate":
            self.seen_context.append(
                gate_context(self.state, "integration").get("instance_id")
            )

    async def _send_state_sync(self, state, change_type, **kwargs):
        self.seen_context.append(
            gate_context(state, "integration").get("instance_id")
        )

    def _set_status(self, state, status):
        state.status = status


@pytest.mark.asyncio
async def test_early_integration_answer_does_not_create_round_acceptance_audit(
    monkeypatch,
):
    from backend.constants import GATE_ROUND_WAIT
    from backend.routes import interaction
    from backend.workflow.synthesis_parts import phases

    state = AnalysisState(
        plan_format="text",
        user_id="owner", current_round=2, integration_cycle=1,
        analysis_phase=AnalysisPhase.INTEGRATION,
        round_wait_seconds=-1,
    )
    _patch_route(
        monkeypatch, interaction, state, on_save=_requires_record,
    )
    publication = _IntegrationHarness()
    publication.state = state
    await publication._publish_integration_gate(
        {"analysis_state": state}, state, [{"direction": "A"}], [],
        no_wait=False,
    )

    async def answer_during_save(*args, **kwargs):
        await interaction._choose_direction_locked(
            "s", "owner",
            DirectionChoice(**_identity(state), directions=[{"direction": "A", "notes": ""}]),
        )

    monkeypatch.setattr(
        phases, "_save_round_boundary_runtime", answer_during_save,
    )
    capture = AsyncMock(return_value="wrong-gate-snapshot")
    monkeypatch.setattr(phases, "capture_decision_snapshot", capture)
    wait = _WaitHarness()
    wait._continue_event.set()
    await wait._wait_for_user_input({"analysis_state": state})

    assert capture.await_args.kwargs["gate"] == GATE_ROUND_WAIT
    assert [record.gate for record in state.gate_decision_records] == [
        "integration",
    ]
    assert state.gate_decision_records[0].snapshot_id is None
    assert gate_context(state, "integration")["presentation_resolved"] is True


@pytest.mark.asyncio
async def test_integration_publication_establishes_context_before_messages():
    state = AnalysisState(
        plan_format="text",
        user_id="owner", current_round=2, integration_cycle=1,
        analysis_phase=AnalysisPhase.INTEGRATION,
    )
    workflow = _IntegrationHarness()
    workflow.state = state
    await workflow._publish_integration_gate(
        {"analysis_state": state}, state, [{"direction": "A"}], [],
        no_wait=False,
    )
    context = gate_context(state, "integration")
    assert context.get("instance_id")
    assert workflow.seen_context == [context["instance_id"]] * 2


@pytest.mark.asyncio
async def test_route_answer_during_integration_publication_uses_same_instance(
    monkeypatch,
):
    from backend.routes import interaction

    state = AnalysisState(
        plan_format="text",
        user_id="owner", current_round=2, integration_cycle=1,
        analysis_phase=AnalysisPhase.INTEGRATION,
    )
    _patch_route(
        monkeypatch, interaction, state, on_save=_requires_record,
    )
    workflow = _IntegrationHarness()
    workflow.state = state
    observed_instance = {}

    async def send(kind, content, agent=None):
        if kind == "integration_gate":
            observed_instance["id"] = gate_context(
                state, "integration",
            )["instance_id"]
            await interaction._choose_direction_locked(
                "s", "owner",
                DirectionChoice(**_identity(state), directions=[{"direction": "A", "notes": ""}]),
            )

    workflow._send_message = send
    await workflow._publish_integration_gate(
        {"analysis_state": state}, state, [{"direction": "A"}], [],
        no_wait=False,
    )
    assert observed_instance["id"] == gate_context(
        state, "integration",
    )["instance_id"]
    assert state.gate_decision_records[0].gate == "integration"
    assert state.direction_selection_records[-1].decision_id == (
        state.gate_decision_records[0].id
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("answer_at", ["save", "capture"])
async def test_early_direction_answer_keeps_matching_snapshot(monkeypatch, answer_at):
    from backend.constants import GATE_DIRECTION_SELECTION
    from backend.routes import interaction
    from backend.workflow.synthesis_parts import phases

    state = AnalysisState(
        plan_format="text",
        user_id="owner", current_round=1, round_wait_seconds=-1,
        analysis_phase=AnalysisPhase.INNOVATION, status=TaskStatus.WAITING_INPUT,
    )
    _patch_route(monkeypatch, interaction, state, on_save=_requires_record)
    begin_gate_context(state, "direction", round_number=1, stage="exploration")

    async def answer():
        await interaction._choose_direction_locked(
            "s", "owner", DirectionChoice(**_identity(state), directions=[{"direction": "A"}]),
        )

    async def save(*args, **kwargs):
        if answer_at == "save":
            await answer()

    async def capture(*args, **kwargs):
        assert kwargs["gate"] == GATE_DIRECTION_SELECTION
        if answer_at == "capture":
            await answer()
        return "direction-snapshot"

    monkeypatch.setattr(phases, "_save_round_boundary_runtime", save)
    monkeypatch.setattr(phases, "capture_decision_snapshot", capture)
    workflow = _WaitHarness()
    workflow._continue_event.set()
    await workflow._wait_for_user_input({"analysis_state": state})
    assert len(state.gate_decision_records) == 1
    assert state.gate_decision_records[0].gate == "direction"
    assert state.gate_decision_records[0].snapshot_id == "direction-snapshot"
