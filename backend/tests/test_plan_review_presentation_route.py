"""The plan-review route answers only the presentation the user actually saw."""
from unittest.mock import AsyncMock, MagicMock

import pytest

import backend.routes.interaction as interaction
from backend.models.api_requests import PlanReviewRequest
from backend.models.schemas import AnalysisState, TaskStatus
from backend.services.gate_decisions import (
    begin_gate_context,
    publish_gate_presentation,
)


def _request():
    request = MagicMock()
    request.state.user_id = "user-1"
    return request


def _state() -> AnalysisState:
    state = AnalysisState(
        user_id="user-1",
        status=TaskStatus.WAITING_PLAN_REVIEW,
        plan_format="text",
    )
    begin_gate_context(state, "plan_review", round_number=0, stage="stage1")
    return state


async def _submit(monkeypatch, state, body):
    async def fake_owner(session_id, user_id):
        return state

    monkeypatch.setattr(interaction, "require_session_ownership", fake_owner)
    monkeypatch.setattr(interaction, "workflows", {})
    return await interaction.submit_plan_review("session-1", _request(), body)


@pytest.mark.asyncio
async def test_stale_revision_is_rejected_without_mutation(monkeypatch):
    state = _state()
    context = publish_gate_presentation(state, "plan_review", wait_seconds=30)
    before = state.model_dump(mode="json")

    with pytest.raises(Exception) as stale:
        await _submit(
            monkeypatch, state,
            PlanReviewRequest(
                action="approve", origin="user",
                gate_instance_id=context["instance_id"],
                presentation_revision=99,
            ),
        )
    assert stale.value.status_code == 409
    assert stale.value.detail == "stale_presentation_revision"
    assert state.status == TaskStatus.WAITING_PLAN_REVIEW
    assert state.model_dump(mode="json") == before


@pytest.mark.asyncio
async def test_countdown_before_deadline_is_rejected(monkeypatch):
    state = _state()
    context = publish_gate_presentation(state, "plan_review", wait_seconds=60)

    with pytest.raises(Exception) as caught:
        await _submit(
            monkeypatch, state,
            PlanReviewRequest(
                action="skip", origin="client_countdown",
                gate_instance_id=context["instance_id"],
                presentation_revision=context["presentation_revision"],
            ),
        )
    assert caught.value.status_code == 409
    assert caught.value.detail == "countdown_before_deadline"
    assert state.status == TaskStatus.WAITING_PLAN_REVIEW


@pytest.mark.asyncio
async def test_countdown_cannot_modify_or_approve(monkeypatch):
    state = _state()
    context = publish_gate_presentation(state, "plan_review", wait_seconds=0)

    for action in ("approve", "modify"):
        with pytest.raises(Exception) as caught:
            await _submit(
                monkeypatch, state,
                PlanReviewRequest(
                    action=action,
                    user_input="change it" if action == "modify" else "",
                    origin="client_countdown",
                    gate_instance_id=context["instance_id"],
                    presentation_revision=context["presentation_revision"],
                ),
            )
        assert caught.value.status_code == 409
        assert caught.value.detail == "countdown_only_allows_skip"


@pytest.mark.asyncio
async def test_countdown_cannot_answer_a_hard_wait(monkeypatch):
    state = _state()
    context = publish_gate_presentation(
        state, "plan_review", wait_seconds=0, hard_wait=True,
        hard_wait_reason="cohort",
    )

    with pytest.raises(Exception) as caught:
        await _submit(
            monkeypatch, state,
            PlanReviewRequest(
                action="skip", origin="client_countdown",
                gate_instance_id=context["instance_id"],
                presentation_revision=context["presentation_revision"],
            ),
        )
    assert caught.value.status_code == 409
    assert caught.value.detail == "countdown_not_allowed_for_hard_wait"


@pytest.mark.asyncio
async def test_countdown_at_deadline_reaches_the_workflow(monkeypatch):
    state = _state()
    context = publish_gate_presentation(state, "plan_review", wait_seconds=0)
    workflow = MagicMock()
    workflow.signal_plan_review.return_value = True
    received = AsyncMock()

    async def fake_owner(session_id, user_id):
        return state

    monkeypatch.setattr(interaction, "require_session_ownership", fake_owner)
    monkeypatch.setattr(interaction, "workflows", {"session-1": workflow})
    monkeypatch.setattr(interaction, "send_gate_action_received", received)
    monkeypatch.setattr(interaction, "async_save_session", AsyncMock(return_value=True))
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())

    response = await interaction.submit_plan_review(
        "session-1",
        _request(),
        PlanReviewRequest(
            action="skip", origin="client_countdown",
            gate_instance_id=context["instance_id"],
            presentation_revision=context["presentation_revision"],
        ),
    )

    assert response.success is True
    workflow.signal_plan_review.assert_called_once_with(
        "skip", "", origin="client_countdown",
    )
    received.assert_awaited_once_with("session-1", state, "plan_review_received")


@pytest.mark.asyncio
async def test_missing_origin_is_rejected(monkeypatch):
    state = _state()
    publish_gate_presentation(state, "plan_review", wait_seconds=30)

    with pytest.raises(Exception) as caught:
        await _submit(
            monkeypatch, state, PlanReviewRequest(action="skip"),
        )
    assert caught.value.status_code == 409
    assert caught.value.detail == "missing_presentation_origin"


def _hard_state() -> AnalysisState:
    from backend.models.schemas import ResearchMandate

    state = _state()
    state.research_mandate = ResearchMandate(
        autonomy="legacy", reserved_decisions=["plan_review"],
    )
    from backend.services.gate_decisions import bind_gate_mandate
    bind_gate_mandate(state, "plan_review", mandate=state.research_mandate)
    publish_gate_presentation(
        state, "plan_review", wait_seconds=-1, hard_wait=True,
        hard_wait_reason="reserved_decision",
        trigger={"code": "reserved_decision", "detail": "reserved"},
    )
    return state


@pytest.mark.asyncio
async def test_hard_wait_rejects_skip(monkeypatch):
    state = _hard_state()
    context = state.pending_gate_context["plan_review"]

    with pytest.raises(Exception) as caught:
        await _submit(
            monkeypatch, state,
            PlanReviewRequest(
                action="skip", origin="user",
                gate_instance_id=context["instance_id"],
                presentation_revision=context["presentation_revision"],
            ),
        )
    assert caught.value.status_code == 409
    assert caught.value.detail == "hard_wait_skip_not_allowed"


@pytest.mark.asyncio
async def test_hard_wait_requires_explicit_confirmation(monkeypatch):
    state = _hard_state()
    context = state.pending_gate_context["plan_review"]

    with pytest.raises(Exception) as caught:
        await _submit(
            monkeypatch, state,
            PlanReviewRequest(
                action="approve", origin="user",
                gate_instance_id=context["instance_id"],
                presentation_revision=context["presentation_revision"],
            ),
        )
    assert caught.value.status_code == 409
    assert caught.value.detail == "hard_wait_confirmation_required"


@pytest.mark.asyncio
async def test_confirmed_hard_wait_approval_reaches_the_workflow(monkeypatch):
    state = _hard_state()
    context = state.pending_gate_context["plan_review"]
    workflow = MagicMock()
    workflow.signal_plan_review.return_value = True
    received = AsyncMock()

    async def fake_owner(session_id, user_id):
        return state

    monkeypatch.setattr(interaction, "require_session_ownership", fake_owner)
    monkeypatch.setattr(interaction, "workflows", {"session-1": workflow})
    monkeypatch.setattr(interaction, "send_gate_action_received", received)
    monkeypatch.setattr(interaction, "async_save_session", AsyncMock(return_value=True))
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())

    response = await interaction.submit_plan_review(
        "session-1",
        _request(),
        PlanReviewRequest(
            action="approve", origin="user",
            gate_instance_id=context["instance_id"],
            presentation_revision=context["presentation_revision"],
            hard_wait_confirmed=True,
        ),
    )

    assert response.success is True
    workflow.signal_plan_review.assert_called_once_with("approve", "")


def test_legacy_reserved_gate_is_a_hard_wait():
    from backend.models.schemas import ResearchMandate
    from backend.workflow.planning_parts.review import _legacy_plan_hard_wait

    state = _state()
    state.research_mandate = ResearchMandate(
        autonomy="legacy", reserved_decisions=["plan_review"],
    )
    from backend.services.gate_decisions import bind_gate_mandate
    bind_gate_mandate(state, "plan_review", mandate=state.research_mandate)
    trigger = _legacy_plan_hard_wait(state, "plan_review", None)
    assert trigger["code"] == "reserved_decision"


def test_reserved_plan_review_covers_the_revision_gate():
    from backend.models.schemas import ResearchMandate
    from backend.services.gate_decisions import bind_gate_mandate
    from backend.services.research_mandate import evaluate_predecision_triggers
    from backend.workflow.planning_parts.review import _legacy_plan_hard_wait

    state = _state()
    mandate = ResearchMandate(
        autonomy="tiered", reserved_decisions=["plan_review"],
    )
    state.research_mandate = mandate
    bind_gate_mandate(state, "plan_revision", mandate=mandate)

    trigger = _legacy_plan_hard_wait(state, "plan_revision", None)
    assert trigger["code"] == "reserved_decision"
    predecision = evaluate_predecision_triggers(state, "plan_revision", mandate)
    assert predecision["code"] == "reserved_decision"


def test_legacy_cohort_precheck_uses_the_accepted_baseline(monkeypatch):
    from backend.models.schemas import (
        AnalysisPlan,
        CohortDeclaration,
        ResearchMandate,
    )
    from backend.services import cohort_design
    from backend.services.gate_decisions import bind_gate_mandate
    from backend.workflow.planning_parts.review import _legacy_plan_hard_wait

    captured = {}

    def fake_trigger(state, plan, declaration, *, baseline=None, mandate=None):
        captured["baseline"] = baseline
        return None

    monkeypatch.setattr(
        cohort_design, "evaluate_plan_cohort_trigger", fake_trigger,
    )
    state = _state()
    mandate = ResearchMandate(objective="x", autonomy="legacy")
    state.research_mandate = mandate
    bind_gate_mandate(state, "plan_review", mandate=mandate)
    plan = AnalysisPlan(
        id="p1", phase="innovation", stage="stage1", body="# Plan",
        status="draft",
        cohort_declaration_draft={
            "scope": "subset", "excluded_samples": ["s1"],
        },
    )
    state.current_plan = plan
    declaration = CohortDeclaration(
        plan_id="p1", plan_version="p1", scope="subset",
        excluded_samples=["s1"], mandate_version=int(mandate.version),
        accepted_by="user",
    )
    state.cohort_declarations = [declaration]

    assert _legacy_plan_hard_wait(state, "plan_review", plan) == {}
    assert captured["baseline"] is declaration


@pytest.mark.asyncio
async def test_cold_revision_gate_answers_the_revision_context(monkeypatch):
    """A reloaded revision gate must answer plan_revision, not plan_review."""
    from backend.models.schemas import AnalysisPlan
    from backend.services.gate_decisions import (
        gate_context, prepare_gate_presentation,
    )

    from backend.models.schemas import AcceptedFoundationInventory

    state = _state()
    state.status = TaskStatus.WAITING_PLAN_REVIEW
    state.plan_format = "text"
    state.accepted_foundation_inventories = [AcceptedFoundationInventory(
        inventory_id="foundation-v1-r1",
        round_number=1,
        plan_id="round1-plan",
        planning_stage="stage1",
        lineage_id="main",
        adata_checkpoint_id="checkpoint-r1",
        steps=[],
    )]
    state.current_plan = AnalysisPlan(
        id="plan-2", phase="innovation", stage="stage2",
        body="# Revised", status="user_reviewing", revision_of="plan-1",
        change_explanation="Reworked the plan.",
        cohort_declaration_draft={"scope": "full"},
    )
    state.plan_versions = [AnalysisPlan(
        id="plan-1", phase="innovation", stage="stage2",
        body="# Old", status="approved", approved_by="user",
    )]
    begin_gate_context(
        state, "plan_revision", round_number=0, stage="stage2",
        plan_id="plan-2",
    )
    context, _created = prepare_gate_presentation(
        state, "plan_revision", wait_seconds=0, plan_id="plan-2",
    )

    async def owner(**kwargs):
        return state

    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(interaction, "workflows", {})
    monkeypatch.setattr(
        interaction, "async_save_session", AsyncMock(return_value=True),
    )
    monkeypatch.setattr(interaction, "_pause_and_restart_ws", AsyncMock())

    response = await interaction.submit_plan_review(
        "session-1", _request(),
        PlanReviewRequest(
            action="approve", origin="user",
            gate_instance_id=context["instance_id"],
            presentation_revision=context["presentation_revision"],
        ),
    )
    assert response.success is True
    assert gate_context(state, "plan_revision")["terminal_recorded"] is True
    records = [
        record for record in state.gate_decision_records
        if record.gate == "plan_revision"
    ]
    assert records and records[-1].actor == "user"
    assert not [
        record for record in state.gate_decision_records
        if record.gate == "plan_review"
    ]


def _review_gate_stub(*, fail_forced_save: bool = False):
    """Minimal legacy plan-review host that records save/message ordering."""
    import asyncio

    from backend.workflow.planning import PlanningMixin

    class _Stub(PlanningMixin):
        def __init__(self):
            self.session_id = "session-1"
            self._plan_review_event = asyncio.Event()
            self._plan_review_action = None
            self.events = []
            self.fail_forced_save = fail_forced_save

        async def _send_message(self, msg_type, content, agent=None):
            self.events.append(("message", msg_type))

        async def _send_state_sync(self, analysis_state, change_type, **kwargs):
            self.events.append((
                "save", change_type, bool(kwargs.get("raise_on_save_error")),
            ))
            if kwargs.get("raise_on_save_error") and self.fail_forced_save:
                raise RuntimeError("disk full")

        def _set_status(self, analysis_state, status):
            analysis_state.status = status

        def _build_plan_dialogue_html(self, history):
            return "<html></html>"

        async def _approve_plan(
            self, state, plan, analysis_state, action, **kwargs,
        ):
            plan.status = "approved" if action == "approved" else "skipped"
            state["plan_approved"] = action == "approved"

        def signal_plan_review(self, action, user_input=None):
            self._plan_review_action = {
                "action": action, "user_input": user_input,
            }
            self._plan_review_event.set()

    return _Stub()


def _review_gate_state():
    from backend.models.schemas import AnalysisPlan, ResearchMandate

    plan = AnalysisPlan(
        id="plan-1",
        phase="exploration",
        body="Do the thing.",
        cohort_declaration_draft={"scope": "full"},
    )
    state = AnalysisState(
        user_id="user-1",
        status=TaskStatus.RUNNING,
        plan_format="text",
        current_round=1,
        round_wait_seconds=30,
        auto_approve_plans=False,
        research_mandate=ResearchMandate(autonomy="legacy"),
        current_plan=plan,
    )
    return {"analysis_state": state, "planning_stage": "stage1"}, state


@pytest.mark.asyncio
async def test_plan_review_is_persisted_before_the_message_is_sent():
    import asyncio

    stub = _review_gate_stub()
    workflow_state, analysis_state = _review_gate_state()
    task = asyncio.create_task(stub._user_review_gate(workflow_state))
    await asyncio.sleep(0.05)

    assert not task.done(), "the gate must wait for the user"
    assert stub.events == [
        ("save", "plan_review", True),
        ("message", "plan_review"),
    ]
    assert analysis_state.status == TaskStatus.WAITING_PLAN_REVIEW

    stub.signal_plan_review("skip")
    await asyncio.wait_for(task, 1)


@pytest.mark.asyncio
async def test_failed_forced_save_never_announces_the_presentation():
    import asyncio

    from backend.services.gate_decisions import gate_context

    stub = _review_gate_stub(fail_forced_save=True)
    workflow_state, analysis_state = _review_gate_state()

    with pytest.raises(RuntimeError, match="disk full"):
        await asyncio.wait_for(stub._user_review_gate(workflow_state), 1)

    assert [event for event in stub.events if event[0] == "message"] == []
    assert analysis_state.status == TaskStatus.RUNNING
    context = gate_context(analysis_state, "plan_review")
    assert "presentation_revision" not in context


def _plan_state_with_plan() -> AnalysisState:
    from backend.models.schemas import AnalysisPlan

    state = AnalysisState(
        user_id="user-1",
        status=TaskStatus.WAITING_PLAN_REVIEW,
        plan_format="text",
        current_round=0,
        current_plan=AnalysisPlan(
            id="plan-1",
            phase="exploration",
            body="Do the thing.",
            cohort_declaration_draft={"scope": "full"},
            stage="stage1",
        ),
    )
    begin_gate_context(
        state, "plan_review", round_number=0, stage="stage1",
        plan_id="plan-1",
    )
    return state


def _patch_cold_submit(monkeypatch, state) -> None:
    async def fake_owner(session_id, user_id):
        return state

    monkeypatch.setattr(interaction, "require_session_ownership", fake_owner)
    monkeypatch.setattr(interaction, "workflows", {})
    monkeypatch.setattr(interaction, "async_save_session", AsyncMock(return_value=True))
    monkeypatch.setattr(interaction, "_pause_and_restart_ws", AsyncMock())


@pytest.mark.asyncio
async def test_countdown_at_deadline_records_the_plan_skip_as_timer(monkeypatch):
    """The frozen countdown is the server timer answering, not the user."""
    from backend.services.gate_decisions import gate_context

    state = _plan_state_with_plan()
    context = publish_gate_presentation(state, "plan_review", wait_seconds=0)
    _patch_cold_submit(monkeypatch, state)

    response = await interaction.submit_plan_review(
        "session-1",
        _request(),
        PlanReviewRequest(
            action="skip", origin="client_countdown",
            gate_instance_id=context["instance_id"],
            presentation_revision=context["presentation_revision"],
        ),
    )

    assert response.success is True
    record = state.gate_decision_records[-1]
    assert record.actor == "timer"
    assert record.action == {"action": "skip"}
    plan_context = gate_context(state, "plan_review")
    assert record.id == plan_context["decision_ids"]["timer"]


@pytest.mark.asyncio
async def test_user_skip_records_the_plan_decision_as_user(monkeypatch):
    from backend.services.gate_decisions import gate_context

    state = _plan_state_with_plan()
    context = publish_gate_presentation(state, "plan_review", wait_seconds=0)
    _patch_cold_submit(monkeypatch, state)

    response = await interaction.submit_plan_review(
        "session-1",
        _request(),
        PlanReviewRequest(
            action="skip", origin="user",
            gate_instance_id=context["instance_id"],
            presentation_revision=context["presentation_revision"],
        ),
    )

    assert response.success is True
    record = state.gate_decision_records[-1]
    assert record.actor == "user"
    plan_context = gate_context(state, "plan_review")
    assert record.id == plan_context["decision_ids"]["terminal"]


@pytest.mark.asyncio
async def test_countdown_before_deadline_records_no_plan_decision(monkeypatch):
    state = _plan_state_with_plan()
    context = publish_gate_presentation(state, "plan_review", wait_seconds=60)
    _patch_cold_submit(monkeypatch, state)

    with pytest.raises(Exception) as caught:
        await interaction.submit_plan_review(
            "session-1",
            _request(),
            PlanReviewRequest(
                action="skip", origin="client_countdown",
                gate_instance_id=context["instance_id"],
                presentation_revision=context["presentation_revision"],
            ),
        )

    assert caught.value.status_code == 409
    assert caught.value.detail == "countdown_before_deadline"
    assert state.gate_decision_records == []


def test_retired_revision_context_does_not_capture_the_next_review():
    from backend.models.schemas import AnalysisPlan
    from backend.routes.interaction import _current_plan_gate

    state = _state()
    state.current_plan = AnalysisPlan(
        id="plan-1", phase="innovation", stage="stage1", body="# Plan",
    )
    revision = begin_gate_context(
        state, "plan_revision", round_number=0, stage="stage1",
        plan_id="plan-1",
    )
    assert _current_plan_gate(state) == "plan_revision"

    revision["presentation_resolved"] = True
    assert _current_plan_gate(state) == "plan_review"

    revision["presentation_resolved"] = False
    revision["plan_id"] = "another-plan"
    assert _current_plan_gate(state) == "plan_review"
