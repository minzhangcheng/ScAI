"""Final Phase 4 regressions through persistence and decision entry points."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from backend.models.schemas import TaskStatus
from backend.tests.test_phase4_lead_regressions import _state


@pytest.mark.asyncio
async def test_failed_disabled_review_capture_is_retried_not_reused(monkeypatch):
    from backend.services import independent_review as service
    from backend.state import sessions

    state = _state(status=TaskStatus.RUNNING)
    monkeypatch.setitem(sessions, state.id, state)
    save = AsyncMock(side_effect=[RuntimeError("capture refused"), state])
    monkeypatch.setattr(service, "_persist", save)
    workflow = SimpleNamespace()
    kwargs = dict(kind="direction", proposal={"action": "select"},
                  round_number=1, mandate=state.research_mandate)
    with pytest.raises(RuntimeError, match="capture refused"):
        await service.review_decision(workflow, state, **kwargs)
    assert not state.independent_reviews
    assert await service.review_decision(workflow, state, **kwargs) is None
    assert save.await_count == 2
    assert len(state.independent_reviews) == 1
    assert not state.independent_reviews[0].reviewer_enabled_snapshot


def test_target_beyond_summary_limit_keeps_its_text_and_all_evidence():
    from backend.services.independent_review import ledger_summary
    from backend.tests.test_phase4_review_readiness_budget import _claim, _link

    state = _state()
    state.claims = [_claim(f"claim-{i}") for i in range(45)]
    state.evidence_links = [_link(f"e-{i}", "claim-44") for i in range(10)]
    rows = ledger_summary(state, required_claim_ids=["claim-44"])
    assert rows[0]["id"] == "claim-44"
    assert rows[0]["text"] == state.claims[-1].text
    assert len(rows[0]["evidence"]) == 10


@pytest.mark.asyncio
@pytest.mark.parametrize("subcontext", ["run_budget", "integration_conclusion_readiness", "mid_batch"])
@pytest.mark.parametrize("save_ok", [True, False])
async def test_ambiguous_interpreted_answer_never_applies_and_followup_is_durable(
    monkeypatch, subcontext, save_ok,
):
    from backend.routes import interaction
    from backend.models.api_requests import EscalationAnswerRequest
    from backend.models.schema_parts.escalations import EscalationRequest

    state = _state(status=TaskStatus.WAITING_INPUT)
    row = EscalationRequest(
        id="question", context="mid_batch" if subcontext == "mid_batch" else "gate",
        question={"text": "Choose", "options": [{"label": "Continue", "action": {"action": "continue"}}]},
        result_summary={"subcontext": subcontext},
    )
    state.escalations = [row]
    pi = SimpleNamespace(interpret_escalation_answer=AsyncMock(return_value={
        "option_index": 0, "followup_question": "Which option?",
    }))
    monkeypatch.setitem(interaction.workflows, state.id, SimpleNamespace(pi_agent=pi))
    monkeypatch.setattr(interaction, "validate_session_id", lambda value: None)
    monkeypatch.setattr(interaction, "require_session_ownership", AsyncMock(return_value=state))
    # Focus this test on the actual parser/commit boundary. Exact-owner guards
    # are exercised separately by the route owner regressions.
    monkeypatch.setattr(interaction, "_validate_free_text_target", AsyncMock())
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    save = AsyncMock(return_value=save_ok)
    monkeypatch.setattr(interaction, "async_save_session", save)
    monkeypatch.setattr(interaction, "_send_gate_state_sync", AsyncMock())
    apply = AsyncMock()
    for name in ("_answer_run_budget_locked", "_answer_integration_conclusion_readiness_locked", "_answer_mid_batch_locked"):
        monkeypatch.setattr(interaction, name, apply)
    request = SimpleNamespace(state=SimpleNamespace(user_id=state.user_id))
    if save_ok:
        result = await interaction.answer_escalation(
            state.id, row.id, request, EscalationAnswerRequest(text="first option"),
        )
        assert result["data"]["status"] == "needs_followup"
        assert state.escalations[0].question_revision == 2
    else:
        with pytest.raises(HTTPException) as error:
            await interaction.answer_escalation(
                state.id, row.id, request, EscalationAnswerRequest(text="first option"),
            )
        assert error.value.status_code == 503
        assert state.escalations[0].question_revision == 1
        assert state.escalations[0].free_text_followup_count == 0
    apply.assert_not_awaited()
    save.assert_awaited_once()
    assert state.escalations[0].status == "open"


def _integration_question_state():
    from backend.models.schema_parts.escalations import EscalationRequest

    state = _state(status=TaskStatus.WAITING_INPUT)
    row = EscalationRequest(
        id="integration-question", context="gate", gate="integration",
        question={
            "text": "Choose how to proceed",
            "options": [{
                "label": "Retry readiness",
                "action": {"action": "retry_integration_readiness"},
            }],
        },
        result_summary={"subcontext": "integration_readiness"},
    )
    state.escalations = [row]
    return state, row


def _patch_text_answer_route(monkeypatch, state, interpreted):
    from backend.routes import interaction

    pi = SimpleNamespace(interpret_escalation_answer=AsyncMock(
        return_value=interpreted,
    ))
    monkeypatch.setitem(interaction.workflows, state.id, SimpleNamespace(pi_agent=pi))
    monkeypatch.setattr(interaction, "validate_session_id", lambda value: None)
    monkeypatch.setattr(
        interaction, "require_session_ownership", AsyncMock(return_value=state),
    )
    monkeypatch.setattr(interaction, "_validate_free_text_target", AsyncMock())
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "async_save_session", AsyncMock(return_value=True))
    monkeypatch.setattr(interaction, "_send_gate_state_sync", AsyncMock())
    return pi


@pytest.mark.asyncio
@pytest.mark.parametrize("interpreted", [
    {"option_index": 9},
    {"action": {"action": "not_allowed"}},
    {"option_index": 0, "followup_question": "Which one?"},
    {"option_index": True, "followup_question": "Which one?"},
    {"bogus": "value"},
])
async def test_integration_readiness_ambiguous_interpretation_only_follows_up(
    monkeypatch, interpreted,
):
    from backend.models.api_requests import EscalationAnswerRequest
    from backend.routes import interaction

    state, row = _integration_question_state()
    _patch_text_answer_route(monkeypatch, state, interpreted)
    handler = AsyncMock()
    monkeypatch.setattr(
        interaction, "_answer_integration_readiness_locked", handler,
    )
    request = SimpleNamespace(state=SimpleNamespace(user_id=state.user_id))
    result = await interaction.answer_escalation(
        state.id, row.id, request, EscalationAnswerRequest(text="that one"),
    )
    assert result["data"]["status"] == "needs_followup"
    assert row.free_text_followup_count == 1
    assert row.question_revision == 2
    handler.assert_not_awaited()

    # Re-submitting the same text is idempotent and never adds a second turn.
    again = await interaction.answer_escalation(
        state.id, row.id, request, EscalationAnswerRequest(text="that one"),
    )
    assert again["data"]["status"] == "needs_followup"
    assert row.question_revision == 2


@pytest.mark.asyncio
async def test_integration_readiness_interpreted_action_reaches_owner(monkeypatch):
    from backend.models.api_requests import EscalationAnswerRequest
    from backend.routes import interaction

    state, row = _integration_question_state()
    _patch_text_answer_route(monkeypatch, state, {"option_index": 0})
    handler = AsyncMock(return_value={"data": {"status": "answered"}})
    monkeypatch.setattr(
        interaction, "_answer_integration_readiness_locked", handler,
    )
    request = SimpleNamespace(state=SimpleNamespace(user_id=state.user_id))
    result = await interaction.answer_escalation(
        state.id, row.id, request, EscalationAnswerRequest(text="retry it"),
    )
    assert result["data"]["status"] == "answered"
    handler.assert_awaited_once()
    assert handler.await_args.kwargs["action"] == {
        "action": "retry_integration_readiness",
    }
    assert row.question_revision == 1


@pytest.mark.asyncio
async def test_new_session_persists_reviewer_setting_in_creation(monkeypatch):
    from backend.routes import sessions as route
    from backend.models.api_requests import StartRequest
    from backend.services import agent_default_secrets, session_lifecycle, session_store

    monkeypatch.setattr(route, "get_db", AsyncMock())
    monkeypatch.setattr(route, "resolve_config_for_user", AsyncMock(return_value=None))
    monkeypatch.setattr(agent_default_secrets, "load_agent_default_secrets", AsyncMock(return_value={}))
    monkeypatch.setattr(session_lifecycle, "register_new_session_generation", AsyncMock())
    monkeypatch.setattr(session_store, "update_session_cache", AsyncMock())
    save = AsyncMock(return_value=True)
    monkeypatch.setattr(route, "async_save_session", save)
    result = await route.start_session(
        SimpleNamespace(state=SimpleNamespace(user_id="owner")),
        StartRequest(instruction="Study", independent_reviewer_enabled=True),
    )
    assert result.success
    save.assert_awaited_once()
    assert save.await_args.args[1].independent_reviewer_enabled is True


def test_integration_readiness_tracks_source_result_and_every_declared_source():
    from backend.models.schema_parts.outputs import RoundResult
    from backend.models.schema_parts.ledger import ClaimRelation
    from backend.services.conclusion_readiness import assess_conclusion_readiness, current_round_readiness
    from backend.tests.test_phase4_review_readiness_budget import _claim

    state = _state(current_round=2)
    state.claims = [_claim("direction"), _claim("integration", scope="integration")]
    source = RoundResult(round_number=1, phase="innovation", claim_ids=["direction"])
    result = RoundResult(round_number=2, phase="integration", claim_ids=["integration"])
    state.round_results = [source, result]
    state.claim_relations = [ClaimRelation(from_claim="integration", to_claim="direction", relation="aggregates")]
    result.conclusion_readiness = assess_conclusion_readiness(state, result, direction_sources=[source])
    assert result.conclusion_readiness.ready
    assert current_round_readiness(state)[1].ready
    source.claim_ids = []
    assert not current_round_readiness(state)[1].ready
    assert result.conclusion_readiness.ready  # Original assessment stays historical.
    source.claim_ids = ["direction"]
    state.claim_relations.append(ClaimRelation(from_claim="integration", to_claim="absent", relation="depends_on"))
    assert not current_round_readiness(state)[1].ready


def test_historical_budget_is_exact_or_explicitly_unavailable():
    from backend.models.schemas import RunBudget
    from backend.services.run_budget import capture_lineage_report_budget, report_projection

    state = _state()
    state.research_mandate.budget = RunBudget(max_wall_clock_minutes=10)
    state.budget_usage.accumulated_active_seconds = 120
    capture_lineage_report_budget(state)
    parent = report_projection(state, state.research_mandate)
    state.restore_branch_id = "child"
    state.budget_usage.accumulated_active_seconds = 999
    state.research_mandate.budget.max_wall_clock_minutes = 99
    assert report_projection(state, state.research_mandate, lineage_id="main") == parent
    state.budget_usage.lineage_report_snapshots = {}
    state.budget_usage.report_frozen_active_seconds = 888  # Unbound old field is not provenance.
    missing = report_projection(state, state.research_mandate, lineage_id="main")
    assert missing["accumulated_active_seconds"] is None
    assert missing["report_frozen_at"] is None
    assert missing["wall_clock_remaining_minutes"] is None
    assert missing["budget_observation_available"] is False


@pytest.mark.asyncio
async def test_direction_admission_rolls_back_with_actual_round_start(monkeypatch):
    from backend.workflow.core import SingleCellAnalysisWorkflow
    from backend.models.schemas import AnalysisPhase

    state = _state(status=TaskStatus.RUNNING, current_round=1, analysis_phase=AnalysisPhase.INNOVATION)
    state.pending_human_input = "Continue the selected direction"
    state.directions_queue = [{"direction": "A"}]
    sends = []

    class Workflow:
        session_id = state.id
        _send_message = AsyncMock()
        pi_agent = SimpleNamespace(process_user_input=AsyncMock(return_value={"action": "continue"}))
        def _set_status(self, current, status):
            current.status = status
        async def _send_state_sync(self, current, event, **kwargs):
            sends.append(event)
            assert current.current_round == 2
            assert len(current.round_loop.direction_round_admissions) == 1
            assert kwargs["raise_on_save_error"] is True
            raise RuntimeError("round commit refused")

    monkeypatch.setattr("backend.workflow.retry.asyncio.sleep", AsyncMock())
    result = await SingleCellAnalysisWorkflow._initialize_round(Workflow(), {"analysis_state": state})
    assert result["failed_node"] == "initialize_round"
    assert "round commit refused" in result["initialize_round_result"]["error"]
    assert sends == ["round_start"] * 4
    assert state.current_round == 1
    assert not state.round_loop.direction_round_admissions
    assert state.pending_human_input == "Continue the selected direction"
    assert state.directions_queue == [{"direction": "A"}]


@pytest.mark.asyncio
async def test_host_question_cannot_be_answered_until_persistence_ack(monkeypatch):
    import asyncio
    from backend.workflow.messaging import MessagingMixin
    from backend.services.run_budget_gate import build_run_budget_row
    from backend.services.run_budget import check_run_budget
    from backend.models.schemas import RunBudget
    from backend.routes import interaction
    from backend.state import sessions

    state = _state(status=TaskStatus.WAITING_INPUT, current_round=1)
    state.research_mandate.budget = RunBudget(max_wall_clock_minutes=1)
    state.budget_usage.accumulated_active_seconds = 120
    row = build_run_budget_row(state, issues=check_run_budget(state, mandate=state.research_mandate),
                               admission_identity=("main", 2), resume_target="initialize_round")
    state.escalations = [row]
    monkeypatch.setitem(sessions, state.id, state)
    entered, release = asyncio.Event(), asyncio.Event()
    async def save(current, **kwargs):
        assert kwargs["force"] is True
        entered.set()
        await release.wait()
        return True
    wf = MessagingMixin()
    wf.session_id = state.id
    wf.message_callback = None
    wf.state_callback = save
    task = asyncio.create_task(wf._send_state_sync(state, "run_budget_gate"))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        with pytest.raises(HTTPException) as error:
            await interaction._validate_free_text_target(state, row)
        assert error.value.status_code == 409
        release.set()
        await asyncio.wait_for(task, 1)
        await interaction._validate_free_text_target(state, row)
        row.question_revision += 1
        with pytest.raises(HTTPException):
            await interaction._validate_free_text_target(state, row)
    finally:
        release.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_real_tool_turn_parks_and_cold_answer_consumes_same_dispatch(monkeypatch, tmp_path):
    from backend.agents import bioinformatics_agent as facade
    from backend.agents.bioinformatics import executor_loop
    from backend.agents.bioinformatics.executor_auxiliary import mid_batch_park_result
    from backend.agents.bioinformatics_agent import BioinformaticsAgent
    from backend.tests.test_bioinfo_context_scopes import _bare_agent
    from backend.models.schemas import AnalysisState
    from backend.models.schema_parts.round_loop import DispatchRecord
    from backend.utils.llm_client import LLMToolResponse, ToolCall
    from backend.utils.settings_provider import BudgetedTextDispatch
    from backend.workflow.agent_nodes import mid_batch
    from backend.routes import interaction
    from backend.services import session_store
    from backend.state import sessions

    client = SimpleNamespace(chat_with_tools=AsyncMock())
    monkeypatch.setattr(BioinformaticsAgent, "llm_client", property(lambda self: client))
    def agent():
        value = _bare_agent(monkeypatch, tmp_path)
        value.session_id = "phase4-real-executor"
        value.sandbox.save_session = AsyncMock(return_value=True)
        value.sandbox.runtime_revision = 1
        value._apply_context_budget = AsyncMock(side_effect=lambda messages, **kwargs:
            BudgetedTextDispatch(messages=messages, report=None, max_tokens=None))
        value._acknowledge_context_budget = AsyncMock()
        return value
    first_agent = agent()
    first_agent.typed_pi_callback = AsyncMock(side_effect=[
        {"outcome": "guidance", "guidance": "Completed first consultation"},
        {"outcome": "escalate", "question": {
            "text": "Choose a method", "options": [
                {"label": "A", "action": {"action": "continue", "guidance": "Use A"}},
                {"label": "B", "action": {"action": "continue", "guidance": "Use B"}},
            ],
        }},
    ])
    monkeypatch.setattr(session_store, "async_save_session", AsyncMock(return_value=True))
    executor_loop.bind_facade(facade)
    state = _state(status=TaskStatus.RUNNING, current_round=1)
    state.id = "phase4-real-executor"
    state.round_loop.additional_execution_dispatches = [DispatchRecord(
        dispatch_id="dispatch-mid", round_number=1, budget_scope="r1:full",
        stage="full", plan_id="", plan_version="", state="executing",
    )]
    monkeypatch.setitem(sessions, state.id, state)
    context = await executor_loop.prepare_loop_context(
        first_agent, state, "Run", max_steps=5,
        resume_from_checkpoint=False, dispatch_id="dispatch-mid",
    )
    response = LLMToolResponse(content="Consult", model="test-model", usage={}, raw_response=None,
        tool_calls=[ToolCall(id=key, name="consult_pi", arguments={"question": key})
                    for key in ("completed", "parked", "not-executed")])
    effects = await executor_loop.process_response(context, response, "bounded method decision")
    outcome = await executor_loop.finish_turn(context, effects)
    assert outcome.value == "mid_batch_park"
    result = await mid_batch_park_result(context)
    assert result["evidence_verified"] is False
    assert result["mid_batch_park"]["executed_tool_ids"] == ["completed"]
    assert first_agent.typed_pi_callback.await_count == 2
    assert any(m.get("tool_call_id") == "not-executed" and m["content"].startswith("[Not executed:")
               for m in context.messages)
    workflow = SimpleNamespace(state_callback=AsyncMock(return_value=True), _send_state_sync=AsyncMock(),
                               _set_status=lambda current, status: setattr(current, "status", status))
    await mid_batch.persist_mid_batch_park(workflow, state, result, {"dispatch_id": "dispatch-mid"})
    cold = AnalysisState.model_validate_json(state.model_dump_json())
    monkeypatch.setitem(sessions, cold.id, cold)
    park = cold.round_loop.mid_batch_parks[0]
    row = cold.escalations[0]
    phases = []
    async def save(session_id, current, **kwargs):
        phases.append(current.round_loop.mid_batch_parks[0].resolution_phase)
        return True
    monkeypatch.setattr(interaction, "async_save_session", save)
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "_send_gate_state_sync", AsyncMock())
    monkeypatch.setattr(session_store, "async_save_session", save)
    monkeypatch.setattr(session_store, "update_session_cache", AsyncMock())
    # This fixture drives the resumed graph below. Capture its scheduling request
    # so a second, unconfigured background workflow cannot race that consumer.
    from backend.services import workflow_runner
    schedule = AsyncMock(return_value=True)
    monkeypatch.setattr(workflow_runner, "start_host_answer_consumer_if_needed", schedule)
    await interaction._answer_mid_batch_locked(cold.id, cold, row, option_index=0)
    schedule.assert_awaited_once_with(cold.id, expected_state=cold, escalation_id=row.id)
    routed = await mid_batch.mid_batch_park_node(workflow, {"analysis_state": cold})
    assert routed["_resume_loop_target"] == "bioinformatics_analysis"
    resumed = await executor_loop.prepare_loop_context(
        agent(), cold, "Run", max_steps=5, resume_from_checkpoint=True, dispatch_id="dispatch-mid",
        mid_batch_resume={
            "park_id": park.id, "checkpoint_name": park.checkpoint_name,
            "question_digest": park.question_digest, "dispatch_id": park.dispatch_id,
            "tool_call_id": park.tool_call_id, "answer_digest": park.answer_digest,
            "answer_guidance": mid_batch.answer_guidance(park), "answer_action": park.answer_action,
        },
    )
    from itertools import groupby

    assert [phase for phase, _group in groupby(phases)] == ["received", "applied", "consumed"]
    assert cold.round_loop.pending_mid_batch_park_id is None
    assert len(cold.round_loop.additional_execution_dispatches) == 1
    assert cold.round_loop.additional_execution_dispatches[0].state == "executing"
    assert [m["content"] for m in resumed.messages if m.get("tool_call_id") == "parked"][0].startswith("PI Response: Use A")
    assert first_agent.typed_pi_callback.await_count == 2
    client.chat_with_tools.assert_not_awaited()


from backend.tests.test_phase2_batch_validation_resume import owner


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", [False, True])
async def test_batch_review_checks_current_material_at_real_apply(owner, monkeypatch, changed):
    from backend.tests.test_phase2_review_fixes import _review_state, _batch_pending
    from backend.workflow.agent_nodes import text_plan_batch as batch
    from backend.services import independent_review as service
    from backend.state import sessions

    state = _review_state()
    state.independent_reviewer_enabled = True
    pending, _dispatch = _batch_pending(state)
    pending.proposal_recorded = True
    pending.projected_round_status = "completed"
    pending.validated_stages = ["model", "budget", "design", "readiness"]
    pending.review = {"control_action": "close_review", "continuation": "stage2_planning"}
    monkeypatch.setitem(sessions, state.id, state)
    monkeypatch.setattr(service, "_persist", AsyncMock(return_value=state))
    monkeypatch.setattr(service, "reviewer_available", lambda *args: True)
    async def review(payload):
        if changed:
            pending.proposed_claims = [{"text": "Changed while awaiting review", "core": True}]
        return {"outcome": "agree", "reasoning": "bounded", "issues": []}
    provider = AsyncMock(side_effect=review)
    owner.supervisor_agent = SimpleNamespace(model="fake", review_independent_decision=provider)
    if changed:
        with pytest.raises(service.ReviewerBusy, match="material changed"):
            await batch._run_text_plan_batch_review(owner, state, {}, "stage1", graph_state={})
        assert not state.batch_reviews
        assert not state.independent_reviews[0].applied
    else:
        await batch._run_text_plan_batch_review(owner, state, {}, "stage1", graph_state={})
        assert len(state.batch_reviews) == 1
        assert state.independent_reviews[0].applied
    provider.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("initial,expected_stage", [("close_review", "budget"), ("request_changes", "readiness")])
async def test_changed_reviewer_answer_reenters_shared_validation(owner, monkeypatch, initial, expected_stage):
    from backend.tests.test_phase2_review_fixes import _review_state, _batch_pending
    from backend.workflow.agent_nodes import text_plan_batch as batch
    from backend.services import independent_review as service
    from backend.routes import interaction
    from backend.models.schemas import RunBudget
    from backend.state import sessions

    state = _review_state()
    state.independent_reviewer_enabled = True
    state.research_mandate.budget = RunBudget(max_additional_cycles=0 if initial == "close_review" else 3)
    pending, _dispatch = _batch_pending(state)
    pending.proposal_recorded = True
    pending.projected_round_status = "completed"
    pending.validated_stages = ["model", "design", "readiness"] if initial == "close_review" else ["model"]
    pending.review = {"control_action": initial, "continuation": "stage2_planning", "requested_change": "Revise method"}
    if initial == "request_changes":
        pending.proposed_claims = [{"text": "Candidate core result", "core": True}]
    monkeypatch.setitem(sessions, state.id, state)
    monkeypatch.setitem(interaction.workflows, state.id, owner)
    monkeypatch.setattr(service, "_persist", AsyncMock(return_value=state))
    monkeypatch.setattr(service, "reviewer_available", lambda *args: True)
    provider = AsyncMock(return_value={"outcome": "disagree", "reasoning": "Needs a decision", "issues": ["limited support"]})
    owner.supervisor_agent = SimpleNamespace(model="fake", review_independent_decision=provider)
    seen = []
    async def answer(workflow, current, row, saved):
        stage = row.result_summary["validation_stage"]
        seen.append(stage)
        if row.result_summary.get("trigger") == "independent_review_disagreement":
            index = 1 if initial == "close_review" else 0
            action = dict(row.question.options[index].action)
        else:
            action = next(
                option.action for option in row.question.options
                if option.action.get("control_action") == "close_review"
                and option.action.get("continuation") in {"stage2_planning", "continue_workflow"}
            )
        await interaction._answer_batch_review_locked(current.id, current, row, action=action)
    monkeypatch.setattr(batch, "_wait_for_batch_answer", answer)
    await batch._run_text_plan_batch_review(owner, state, {}, "stage1", graph_state={})
    assert seen[0] == "model"
    assert expected_stage in seen[1:]
    assert pending.decision_finalized
    assert pending.validation_actor == "user"
    provider.assert_awaited_once()


def test_restored_readiness_preserves_exact_source_results():
    from backend.models.schema_parts.outputs import RoundResult
    from backend.models.schema_parts.ledger import ClaimRelation
    from backend.services.conclusion_readiness import assess_conclusion_readiness, current_round_readiness
    from backend.tests.test_phase4_review_readiness_budget import _claim
    from backend.workflow.direction_coverage import clone_round_results_for_branch, normalize_legacy_round_result

    state = _state(current_round=2)
    state.claims = [_claim("direction"), _claim("integration", scope="integration", created_round=2)]
    source = RoundResult(round_number=1, phase="innovation", claim_ids=["direction"])
    result = RoundResult(round_number=2, phase="integration", claim_ids=["integration"])
    source = normalize_legacy_round_result(source)
    result = normalize_legacy_round_result(result)
    state.round_results = [source, result]
    state.claim_relations = [ClaimRelation(from_claim="integration", to_claim="direction", relation="aggregates")]
    result.conclusion_readiness = assess_conclusion_readiness(state, result, direction_sources=[source])
    state.round_results = clone_round_results_for_branch(
        state.round_results, branch_id="child", branch_label="Restored",
        source_snapshot_id="snapshot", source_lineage_id="main",
    )
    state.restore_branch_id = "child"
    assert current_round_readiness(state)[1].ready, current_round_readiness(state)[1].missing
    state.round_results = [r for r in state.round_results if not (r.lineage_id == "child" and r.round_number == 1)]
    assert not current_round_readiness(state)[1].ready


def test_report_limitations_use_exact_inherited_rounds():
    from backend.models.schema_parts.outputs import RoundResult
    from backend.services.independent_review import report_material

    state = _state(restore_branch_id="child")
    state.round_results = [RoundResult(round_number=1, phase="innovation", lineage_id="child", inherited_from_lineage_id="main")]
    rows = [
        {"lineage_id": "main", "round_number": 1, "detail": "Visible", "limitations": ["Visible"]},
        {"lineage_id": "main", "round_number": 9, "detail": "Future", "limitations": ["Future"]},
    ]
    state.sandbox_state = {"conclusion_limitations": rows, "run_budget_limitation_records": rows}
    material = report_material(state, "child")
    assert [r["detail"] for r in material["conclusion_limitations"]] == ["Visible"]
    assert material["run_budget"]["limitations"] == ["Visible"]
    assert material["run_budget"]["limitation_records"][0]["inherited"] is True
