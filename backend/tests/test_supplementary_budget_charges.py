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
from backend.services.gate_actions import _apply_supplementary_action
from backend.services.gate_decisions import begin_gate_context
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
    state.gate_decision_records.append(
        GateDecisionRecord(
            id="dec-recovered",
            gate="annotation",
            actor="co_pi",
            round_number=2,
            action={"action": "supplementary"},
        )
    )
    record = {
        "request_id": "supp_legacy",
        "decision_id": "dec-recovered",
        "request_scope_id": "supp_scope_legacy",
    }
    charge = ensure_request_admission(state, record)
    assert charge is not None
    assert record["charge_id"] == charge.id
    assert charge.decision_id == "dec-recovered"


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
    state.gate_decision_records.append(
        GateDecisionRecord(
            id=f"dec-known-{actor}",
            gate="annotation",
            actor=actor,
            round_number=2,
            action={"action": "supplementary"},
        )
    )
    record = {
        "request_id": f"supp_known_{actor}",
        "decision_id": f"dec-known-{actor}",
        "request_scope_id": f"scope-known-{actor}",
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
        "backend.services.session_store.async_save_session", AsyncMock(),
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
    state.gate_decision_records.append(
        GateDecisionRecord(
            id="dec-late", gate="annotation", actor="co_pi",
            round_number=2, action={"action": "supplementary"},
        )
    )
    record = {
        "request_id": "supp_late",
        "decision_id": "dec-late",
        "request_scope_id": "scope-late",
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
