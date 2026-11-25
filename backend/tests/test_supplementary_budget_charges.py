"""C: typed supplementary charges share the one execution-cycle budget."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from backend.agents.pi.gate_decisions import (
    GateDecisionMixin,
    _render_alternatives,
    _render_user_options,
)
from backend.models.schemas import (
    AnalysisPlan,
    AnalysisState,
    GateDecisionRecord,
    ResearchMandate,
    RunBudgetUsage,
    TaskStatus,
)
from backend.services.execution_cycles import additional_cycles_used
from backend.services.gate_actions import (
    _apply_supplementary_action,
    apply_gate_action,
)
from backend.services.gate_decisions import begin_gate_context, bind_gate_mandate
from backend.services.supplementary_budget import (
    SupplementaryBudgetError,
    admit_supplementary_charge,
    budget_status,
    charge_for_request,
    ensure_request_admission,
    resolve_supplementary_scope,
    validate_supplementary_admission,
)


def _state(**values) -> AnalysisState:
    base = dict(
        id="supp-budget",
        user_id="u",
        status=TaskStatus.WAITING_ANNOTATION,
        current_round=2,
        plan_format="text",
    )
    base.update(values)
    return AnalysisState(**base)


def _charge(state, request_id: str, *, actor: str = "co_pi") -> None:
    admit_supplementary_charge(
        state,
        request_id=request_id,
        gate="annotation",
        decision_id=f"dec-{request_id}",
        actor=actor,
        source="test",
    )


def _exhaust_cycles(state, count: int = 3) -> None:
    for index in range(count):
        _charge(state, f"supp_used_{index}")


def _frozen_gate_policy(
    state: AnalysisState, gate: str, instance_id: str, mandate=None,
) -> str:
    """One gate instance that saved the policy it was presented under."""
    begin_gate_context(
        state, gate, instance_id=instance_id,
        round_number=state.current_round,
    )
    bind_gate_mandate(state, gate, mandate=mandate)
    return instance_id


def _wall_clock_exhausted_state() -> AnalysisState:
    return _state(
        research_mandate=ResearchMandate(
            version=2,
            budget={"max_wall_clock_minutes": 1},
        ),
        budget_usage=RunBudgetUsage(
            accumulated_active_seconds=120,
            active_since=datetime.now(timezone.utc),
        ),
    )


def test_shared_cycle_projection_counts_charges_and_dispatches():
    state = _state()
    assert budget_status(state)["cycles_remaining"] == 3
    _exhaust_cycles(state, 2)
    status = budget_status(state)
    assert status["cycles_used"] == 2
    assert status["cycles_remaining"] == 1
    assert additional_cycles_used(state, budget_scope=status["budget_scope"]) == 2


def test_user_supplementary_is_charged_but_exempt_from_cycles():
    state = _state()
    scope, = (resolve_supplementary_scope(state)[1],)
    _exhaust_cycles(state, 3)
    validate_supplementary_admission(state, actor="user")
    charge = admit_supplementary_charge(
        state, request_id="supp_user", gate="annotation", actor="user",
    )
    assert charge.counts_toward_budget is False
    assert budget_status(state, budget_scope_value=scope)["cycles_remaining"] == 0


def test_automatic_supplementary_is_blocked_at_zero_remaining_cycles():
    state = _state()
    _exhaust_cycles(state, 3)
    with pytest.raises(SupplementaryBudgetError) as failure:
        validate_supplementary_admission(state, actor="co_pi")
    assert failure.value.code == "supplementary_cycle_budget_exhausted"


def test_loop_projection_exposes_shared_and_wall_clock_budget():
    state = _state(
        research_mandate=ResearchMandate(
            version=2,
            budget={"max_wall_clock_minutes": 1},
        ),
        budget_usage=RunBudgetUsage(
            accumulated_active_seconds=120,
            active_since=datetime.now(timezone.utc),
        ),
    )
    _exhaust_cycles(state, 1)
    projection = state.public_loop_projection()
    assert projection["wall_clock_exhausted"] is True
    assert "wall_clock_budget_exhausted" in projection["budget_blocked_codes"]
    assert projection["additional_execution_cycles_used"] in {None, 1}


def test_wall_clock_exhaustion_blocks_even_a_user_request():
    state = _state(
        research_mandate=ResearchMandate(
            version=2,
            budget={"max_wall_clock_minutes": 1},
        ),
        budget_usage=RunBudgetUsage(
            accumulated_active_seconds=120,
            active_since=datetime.now(timezone.utc),
        ),
    )
    for actor in ("user", "co_pi"):
        with pytest.raises(SupplementaryBudgetError) as failure:
            validate_supplementary_admission(state, actor=actor)
        assert failure.value.code == "wall_clock_budget_exhausted"


def test_gate_action_creates_one_charge_with_frozen_scope_and_links_request():
    state = _state()
    state.current_plan = AnalysisPlan(
        id="plan-7", version="v3", phase="exploration", stage="stage2",
        body="b" * 40,
    )
    context = begin_gate_context(state, "annotation", round_number=2)
    result = _apply_supplementary_action(
        state, "annotation",
        target="annotation",
        action={"action": "supplementary", "request_text": "profile X"},
        actor="co_pi",
        rationale="additional profiling",
        context=context,
        meta={"gate_instance_id": context["instance_id"]},
    )
    request_id = result.supplementary_request_id
    charge = charge_for_request(state, request_id)
    assert charge is not None
    assert charge.counts_toward_budget is True
    assert charge.stage == "stage2"
    assert charge.budget_scope == "r2:stage2"
    assert charge.decision_id
    record = state.sandbox_state["supplementary_requests_v1"][request_id]
    assert record["charge_id"] == charge.id
    assert record["budget_scope"] == "r2:stage2"


def test_gate_action_refuses_automatic_supplementary_without_cycles():
    state = _state()
    _exhaust_cycles(state, 3)
    context = begin_gate_context(state, "annotation", round_number=2)
    with pytest.raises(SupplementaryBudgetError):
        _apply_supplementary_action(
            state, "annotation",
            target="annotation",
            action={"action": "supplementary", "request_text": "profile X"},
            actor="co_pi",
            rationale="",
            context=context,
            meta={"gate_instance_id": context["instance_id"]},
        )
    assert not state.round_loop.supplementary_charges[3:]
    assert not (state.sandbox_state.get("supplementary_requests_v1") or {})


def test_start_recovers_a_charge_from_decision_evidence():
    state = _state()
    instance_id = _frozen_gate_policy(state, "annotation", "gate-recovered")
    state.gate_decision_records.append(
        GateDecisionRecord(
            id="dec-recovered",
            gate="annotation",
            actor="co_pi",
            round_number=2,
            gate_instance_id=instance_id,
            action={"action": "supplementary"},
        )
    )
    record = {
        "request_id": "supp_legacy",
        "decision_id": "dec-recovered",
        "request_scope_id": "supp_scope_legacy",
        "budget_scope": "r2:full",
    }
    charge = ensure_request_admission(state, record)
    assert charge is not None
    assert record["charge_id"] == charge.id
    assert charge.decision_id == "dec-recovered"
    assert charge.budget_scope == "r2:full"
    assert record["budget_scope_source"] == "recorded"


def test_start_rejects_uncertain_provenance_without_free_execution():
    state = _state()
    record = {"request_id": "supp_unknown", "decision_id": ""}
    with pytest.raises(SupplementaryBudgetError) as excinfo:
        ensure_request_admission(state, record)
    assert excinfo.value.code == "supplementary_admission_unknown"
    assert record["admission_uncertain"] is True
    assert record["admission_source"] == "unknown"
    assert charge_for_request(state, "supp_unknown") is None
    assert state.round_loop.supplementary_charges == []


@pytest.mark.parametrize(("actor", "counts_toward_budget"), [
    ("user", False),
    ("co_pi", True),
    ("timer", True),
])
def test_start_keeps_known_provenance_actor_behaviour(actor, counts_toward_budget):
    state = _state()
    instance_id = _frozen_gate_policy(
        state, "annotation", f"gate-known-{actor}",
    )
    state.gate_decision_records.append(
        GateDecisionRecord(
            id=f"dec-known-{actor}",
            gate="annotation",
            actor=actor,
            round_number=2,
            gate_instance_id=instance_id,
            action={"action": "supplementary"},
        )
    )
    record = {
        "request_id": f"supp_known_{actor}",
        "decision_id": f"dec-known-{actor}",
        "request_scope_id": f"scope-known-{actor}",
        "budget_scope": "r2:full",
    }
    charge = ensure_request_admission(state, record)
    assert charge.request_id == f"supp_known_{actor}"
    assert charge.actor == actor
    assert charge.counts_toward_budget is counts_toward_budget
    assert record["charge_id"] == charge.id
    assert record["charge_actor"] == actor
    assert record.get("admission_uncertain") is None


@pytest.mark.asyncio
async def test_unknown_provenance_request_does_not_enter_planning(monkeypatch):
    from unittest.mock import AsyncMock

    from backend.workflow.core import SingleCellAnalysisWorkflow
    from backend.workflow.core_parts import supplementary

    now = datetime.now(timezone.utc).isoformat()
    state = _state(
        sandbox_state={
            "supplementary_requests_v1": {
                "supp_unknown": {
                    "request_id": "supp_unknown",
                    "request_text": "investigate unknown provenance",
                    "target": "annotation",
                    "round_number": 2,
                    "request_scope_id": "scope-unknown",
                    "status": "queued",
                    "created_at": now,
                    "updated_at": now,
                },
            },
        },
    )
    workflow = SingleCellAnalysisWorkflow.__new__(SingleCellAnalysisWorkflow)
    workflow.session_id = str(state.id)
    workflow._send_message = AsyncMock()
    workflow.pi_agent = SimpleNamespace(
        plan_supplementary_analysis=AsyncMock(),
    )
    monkeypatch.setattr(
        "backend.services.session_store.async_save_session", AsyncMock(return_value=True),
    )

    await supplementary._run_supplementary_analysis(
        workflow, state, "supp_unknown", "annotation",
    )

    record = state.sandbox_state["supplementary_requests_v1"]["supp_unknown"]
    assert record["status"] == "failed"
    assert record["budget_blocked"] == "supplementary_admission_unknown"
    assert state.round_loop.supplementary_charges == []
    workflow.pi_agent.plan_supplementary_analysis.assert_not_awaited()
    workflow._send_message.assert_awaited()
    message = workflow._send_message.await_args.args[1]
    assert "Supplementary analysis was not started" in message


def test_start_blocks_a_recovered_automatic_request_without_cycles():
    state = _state()
    _exhaust_cycles(state, 3)
    instance_id = _frozen_gate_policy(state, "annotation", "gate-late")
    state.gate_decision_records.append(
        GateDecisionRecord(
            id="dec-late", gate="annotation", actor="co_pi",
            round_number=2, gate_instance_id=instance_id,
            action={"action": "supplementary"},
        )
    )
    record = {
        "request_id": "supp_late",
        "decision_id": "dec-late",
        "request_scope_id": "scope-late",
        "budget_scope": "r2:full",
    }
    with pytest.raises(SupplementaryBudgetError):
        ensure_request_admission(state, record)
    assert charge_for_request(state, "supp_late") is None


def test_charges_round_trip_through_state_serialization():
    state = _state()
    _charge(state, "supp_round_trip")
    dumped = state.model_dump(mode="json")
    restored = AnalysisState.model_validate(dumped)
    assert len(restored.round_loop.supplementary_charges) == 1
    charge = restored.round_loop.supplementary_charges[0]
    assert charge.request_id == "supp_round_trip"
    assert charge.admitted_at.tzinfo is not None


class _PolicyHarness(GateDecisionMixin):
    def __init__(self, payload: dict):
        self.payload = payload
        self.prompts: list[str] = []

    async def chat(self, prompt, **kwargs):
        import json

        self.prompts.append(prompt)
        return json.dumps(self.payload)

    @staticmethod
    def _safe_parse_json(response, default=None):
        import json

        try:
            return json.loads(response)
        except Exception:
            return default


@pytest.mark.asyncio
async def test_prompt_drops_automatic_supplementary_when_cycles_are_gone():
    state = _state()
    _exhaust_cycles(state, 3)
    harness = _PolicyHarness(
        {
            "action": {"action": "accept_pi_labels"},
            "options": [
                {"label": "Keep", "action": {"action": "confirm", "overrides": []}},
                {"label": "Stop", "action": {"action": "confirm", "overrides": []}},
            ],
            "recommended": 0,
            "rationale": "r",
            "question": "q",
            "why_asking": "w",
            "impact_if_wrong": "i",
        }
    )
    await harness._gate_policy_decision(
        state, "annotation", "evidence", gate_context={},
    )
    prompt = harness.prompts[0]
    assert "0 cycle(s) remaining" in prompt
    assert "Automatic supplementary analysis is unavailable" in prompt
    action_schema = prompt.split(
        "Choose exactly one control action",
    )[1].split("Each option.action")[0]
    assert '"action":"supplementary"' not in action_schema
    # A direct user option is still legal: user requests do not consume cycles.
    assert '"action":"supplementary"' in prompt


def test_schema_renderers_filter_only_when_asked():
    assert "supplementary" in _render_alternatives("annotation")
    assert "supplementary" not in _render_alternatives(
        "annotation", allow_supplementary=False,
    )
    assert "supplementary" in _render_user_options(
        "annotation", allow_supplementary=True,
    )
    assert "supplementary" not in _render_user_options(
        "annotation", allow_supplementary=False,
    )


def test_start_rechecks_wall_clock_for_an_already_admitted_charge():
    state = _wall_clock_exhausted_state()
    _charge(state, "supp_admitted")
    record = {
        "request_id": "supp_admitted",
        "decision_id": "dec-supp_admitted",
    }
    with pytest.raises(SupplementaryBudgetError) as failure:
        ensure_request_admission(state, record)
    assert failure.value.code == "wall_clock_budget_exhausted"
    assert record["charge_id"] == charge_for_request(
        state, "supp_admitted",
    ).id


def test_start_does_not_reject_an_admitted_charge_with_its_own_cycles():
    state = _state()
    _exhaust_cycles(state, 3)
    record = {
        "request_id": "supp_used_0",
        "decision_id": "dec-supp_used_0",
    }
    charge = ensure_request_admission(state, record)
    assert charge.request_id == "supp_used_0"


@pytest.mark.asyncio
async def test_admitted_start_refuses_after_wall_clock_exhaustion(monkeypatch):
    from unittest.mock import AsyncMock

    from backend.workflow.core import SingleCellAnalysisWorkflow
    from backend.workflow.core_parts import supplementary

    now = datetime.now(timezone.utc).isoformat()
    state = _wall_clock_exhausted_state()
    _charge(state, "supp_paid")
    paid = charge_for_request(state, "supp_paid")
    state.sandbox_state = {
        "supplementary_requests_v1": {
            "supp_paid": {
                "request_id": "supp_paid",
                "charge_id": paid.id,
                "request_text": "investigate",
                "target": "annotation",
                "round_number": 2,
                "request_scope_id": "scope-paid",
                "status": "queued",
                "created_at": now,
                "updated_at": now,
            },
        },
    }
    workflow = SingleCellAnalysisWorkflow.__new__(SingleCellAnalysisWorkflow)
    workflow.session_id = str(state.id)
    workflow._send_message = AsyncMock()
    workflow.pi_agent = SimpleNamespace(
        plan_supplementary_analysis=AsyncMock(),
    )
    monkeypatch.setattr(
        "backend.services.session_store.async_save_session", AsyncMock(return_value=True),
    )

    await supplementary._run_supplementary_analysis(
        workflow, state, "supp_paid", "annotation",
    )

    record = state.sandbox_state["supplementary_requests_v1"]["supp_paid"]
    assert record["status"] == "budget_blocked"
    assert record["budget_blocked"] == "wall_clock_budget_exhausted"
    workflow.pi_agent.plan_supplementary_analysis.assert_not_awaited()


def test_start_freezes_recorded_budget_scope_on_recovery():
    state = _state(current_round=2)
    state.current_plan = AnalysisPlan(
        id="plan-new", version="v9", phase="exploration", stage="stage2",
        body="b" * 40,
    )
    instance_id = _frozen_gate_policy(state, "annotation", "gate-old")
    state.gate_decision_records.append(
        GateDecisionRecord(
            id="dec-old", gate="annotation", actor="co_pi",
            round_number=1, gate_instance_id=instance_id,
            action={"action": "supplementary"},
        )
    )
    # The *current* scope is exhausted; the recorded r1:stage1 scope is not.
    _exhaust_cycles(state, 3)
    record = {
        "request_id": "supp_old_scope",
        "decision_id": "dec-old",
        "request_scope_id": "scope-old",
        "round_number": 1,
        "stage": "stage1",
        "budget_scope": "r1:stage1",
        "plan_id": "plan-old",
        "plan_version": "v1",
        "dispatch_id": "dispatch-old",
    }
    charge = ensure_request_admission(state, record)
    assert charge.budget_scope == "r1:stage1"
    assert charge.stage == "stage1"
    assert charge.round_number == 1
    assert charge.plan_id == "plan-old"
    assert charge.plan_version == "v1"
    assert charge.dispatch_id == "dispatch-old"
    assert record["budget_scope_source"] == "recorded"


def test_start_returns_unrecorded_scope_to_the_original_gate():
    """A missing scope is not replaced by whatever stage happens to be current."""
    state = _state()
    state.gate_decision_records.append(
        GateDecisionRecord(
            id="dec-fallback", gate="annotation", actor="user",
            round_number=2, action={"action": "supplementary"},
        )
    )
    record = {"request_id": "supp_fallback", "decision_id": "dec-fallback"}
    with pytest.raises(SupplementaryBudgetError) as failure:
        ensure_request_admission(state, record)
    assert failure.value.code == "supplementary_admission_unknown"
    assert record["admission_uncertain"] is True
    assert record.get("budget_scope_source") != "current"
    assert charge_for_request(state, "supp_fallback") is None
    assert state.round_loop.supplementary_charges == []


def test_compaction_keeps_charge_and_decision_correlation():
    from backend.workflow.core_parts.supplementary import _compact_terminal_requests

    state = _state()
    _charge(state, "supp_old")
    charge = charge_for_request(state, "supp_old")
    request_map = {
        f"supp_{index}": {
            "request_id": f"supp_{index}",
            "status": "settled",
            "target": "annotation",
            "round_number": 2,
            "request_scope_id": "scope",
            "updated_at": f"2024-01-01T00:00:{index:02d}",
        }
        for index in range(101)
    }
    request_map["supp_old"] = {
        "request_id": "supp_old",
        "status": "settled",
        "target": "annotation",
        "round_number": 2,
        "request_scope_id": "scope-old",
        "charge_id": charge.id,
        "decision_id": charge.decision_id,
        "charge_actor": "co_pi",
        "charge_counts_toward_budget": True,
        "budget_scope": charge.budget_scope,
        "stage": charge.stage,
        "updated_at": "2023-12-31T00:00:00",
    }
    assert _compact_terminal_requests(state, request_map) is True
    compacted = request_map["supp_old"]
    assert compacted["compacted"] is True
    assert compacted["charge_id"] == charge.id
    assert compacted["decision_id"] == charge.decision_id
    assert compacted["budget_scope"] == charge.budget_scope
    # The typed charge is the source of truth, so correlation survives long
    # after the request payload has been compacted away.
    assert charge_for_request(state, "supp_old") is charge


def test_apply_replay_with_an_existing_decision_id_is_protected():
    state = _state()
    context = begin_gate_context(state, "annotation", round_number=2)
    action = {"action": "supplementary", "request_text": "profile X"}
    first = apply_gate_action(
        state, "annotation", action,
        actor="co_pi", decision_id="dec-fixed-supp",
        effective_context=context,
    )
    assert first.supplementary_request_id
    second = apply_gate_action(
        state, "annotation", action,
        actor="co_pi", decision_id="dec-fixed-supp",
        effective_context=context,
    )
    assert second.already_applied is True
    assert second.supplementary_request_id == first.supplementary_request_id
    assert len(state.round_loop.supplementary_charges) == 1
    request_map = state.sandbox_state["supplementary_requests_v1"]
    assert list(request_map) == [first.supplementary_request_id]
    charge = charge_for_request(state, first.supplementary_request_id)
    assert charge.decision_id == "dec-fixed-supp"
