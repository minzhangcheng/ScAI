"""T4 plan §7.1/§7.2: skip receipts and the legacy supplementary owner.

These drive the production seams: the real supplementary route, the real
presentation/receipt API, the real retirement/authority service, the real
``/resume`` handler and a real JSON session file.  Only session ownership, the
workflow signal sink and the save writer are stood in, because a live agent
graph is not part of the acceptance contract for these rules.

The second half of the module covers the *cold* half of §7.2 (T4-07/07b/12/13/
14): a session loaded from the file it was saved to, the production queue
rebuild, the production wake arbitration and the one shared finish tail.
"""
from __future__ import annotations

import asyncio
import json
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from backend.models.api_requests import HumanInputRequest, SupplementaryAnalysisRequest
from backend.models.schemas import (
    AnalysisState, ResearchMandate, TaskStatus,
)
from backend.routes import interaction
from backend.services.gate_decisions import (
    begin_gate_context, bind_gate_mandate, gate_context,
    publish_gate_presentation,
)
from backend.services.gate_presentation import presentation_error
from backend.services.supplementary_authority import (
    REPORT_REGENERATED_FOR, bind_legacy_retirement, executing_owner,
    legacy_candidates, presentation_retired, retirement_of,
    supplementary_execution_authority, supplementary_resume_projection,
    finish_supplement_presentation,
)
from backend.services.restart_intent import arm_restart_intent, restart_intent_of

GATE = "round_acceptance"


def _legacy_state(state_id="t4", *, status=TaskStatus.WAITING_INPUT):
    state = AnalysisState(
        id=state_id,
        user_id="owner",
        current_round=1,
        status=status,
        plan_format="text",
        research_mandate=ResearchMandate(autonomy="legacy"),
    )
    state.lifecycle_generation = 1
    return state


def _published(state, gate=GATE, *, wait=-1):
    begin_gate_context(state, gate, round_number=1, stage="exploration")
    bind_gate_mandate(state, gate)
    return publish_gate_presentation(state, gate, wait_seconds=wait)


def _request(state, request_id="supp_r", *, target="round", status="queued", **updates):
    gate = {
        "round": "round_acceptance",
        "direction": "direction",
        "annotation": "annotation",
    }.get(str(target), str(target))
    context = gate_context(state, gate)
    record = {
        "request_id": request_id,
        "target": target,
        "status": status,
        "round_number": int(state.current_round),
        "gate_instance_id": context.get("instance_id"),
        "presentation_revision": context.get("presentation_revision"),
        "client_lineage_id": "main",
        "charge_id": f"charge_{request_id}",
        "created_at": "2026-01-01T00:00:00+00:00",
    }
    record.update(updates)
    sandbox = dict(state.sandbox_state or {})
    requests = dict(sandbox.get("supplementary_requests_v1") or {})
    requests[request_id] = record
    sandbox["supplementary_requests_v1"] = requests
    state.sandbox_state = sandbox
    return record


def _retire(state, request_id="supp_r", *, migrated=False):
    from backend.services.supplementary_authority import retire_for_supplement

    context = gate_context(state, GATE)
    return retire_for_supplement(
        context,
        request_id=request_id,
        gate=GATE,
        instance_id=context.get("instance_id"),
        presentation_revision=context.get("presentation_revision"),
        lineage_id="main",
        migrated=migrated,
    )


def test_t4_retired_display_refuses_answers_and_timers_for_its_own_revision():
    """§7.2.1/7.2.2: the retired display has one result and no clock."""
    state = _legacy_state()
    context = _published(state)
    old_identity = (context["instance_id"], context["presentation_revision"])
    _request(state)
    record = _retire(state)

    assert record and record["request_id"] == "supp_r"
    assert presentation_retired(gate_context(state, GATE))
    assert not gate_context(state, GATE).get("presentation_resolved")
    assert gate_context(state, GATE).get("deadline_at") is None
    assert presentation_error(
        state, GATE, origin="user",
        gate_instance_id=old_identity[0],
        presentation_revision=old_identity[1],
    ) == "supplementary_in_progress"

    # The successor revision is a new display: it is answerable again.
    fresh = publish_gate_presentation(state, GATE, wait_seconds=-1)
    assert fresh["presentation_revision"] != old_identity[1]
    assert not presentation_retired(gate_context(state, GATE))
    assert presentation_error(
        state, GATE, origin="user",
        gate_instance_id=fresh["instance_id"],
        presentation_revision=fresh["presentation_revision"],
    ) == ""


def test_t4_authority_prefers_retirement_then_intent_and_rejects_foreign_lineage():
    """§7.2.5: additive evidence, exact lineage; a sibling request is not authority."""
    state = _legacy_state()
    _published(state)
    _request(state)
    _retire(state)

    verdict = supplementary_execution_authority(
        state, GATE, gate_context(state, GATE), "supp_r",
    )
    assert verdict.accepted and verdict.reason == "retirement"

    # Without the retirement the round-2 exact match still authorizes it
    # (§3.7 keeps every earlier evidence path); nothing is lost by migrating.
    gate_context(state, GATE).pop("retired_for_supplement", None)
    verdict = supplementary_execution_authority(
        state, GATE, gate_context(state, GATE), "supp_r",
    )
    assert verdict.accepted and verdict.reason == "legacy_match"


@pytest.mark.asyncio
async def test_t4_cold_intent_authorizes_the_named_request_only():
    """§7.2.5: a cold resume intent names exactly the request it starts."""
    state = _legacy_state()
    context = _published(state)
    _request(state)

    await arm_restart_intent(
        state,
        "cold_gate_consumer",
        gate=GATE,
        instance_id=context["instance_id"],
        presentation_revision=context["presentation_revision"],
        lineage_id="main",
        supplementary_request_id="supp_r",
        source="cold_supplementary_resume",
    )
    verdict = supplementary_execution_authority(
        state, GATE, gate_context(state, GATE), "supp_r",
    )
    assert verdict.accepted and verdict.reason == "restart_intent"
    assert not supplementary_execution_authority(
        state, GATE, gate_context(state, GATE), "supp_other",
    ).accepted

    # A request from another branch is never authority, even by exact name.
    _request(state, "supp_branch", client_lineage_id="restored-branch")
    state.restart_intent = None
    assert not supplementary_execution_authority(
        state, GATE, gate_context(state, GATE), "supp_branch",
    ).accepted


def test_t4_legacy_migration_binds_only_a_unique_request():
    """§7.2.5/T4-12: one match is bound once; two matches bind nothing."""
    state = _legacy_state()
    _published(state)
    _request(state, "supp_one")
    _request(state, "supp_two")

    context = gate_context(state, GATE)
    assert len(legacy_candidates(state, GATE, context)) == 2
    assert bind_legacy_retirement(state, GATE) is None
    assert retirement_of(gate_context(state, GATE)) is None
    assert supplementary_resume_projection(
        state, GATE, gate_context(state, GATE),
    ) is None

    requests = dict(state.sandbox_state["supplementary_requests_v1"])
    requests.pop("supp_two")
    state.sandbox_state = {
        **(state.sandbox_state or {}),
        "supplementary_requests_v1": requests,
    }
    bound = bind_legacy_retirement(state, GATE)
    assert bound and bound["request_id"] == "supp_one" and bound["migrated"]
    assert supplementary_execution_authority(
        state, GATE, gate_context(state, GATE), "supp_one",
    ).accepted
    # Binding is idempotent: the first retirement revision is kept.
    revision = bound["presentation_revision"]
    again = bind_legacy_retirement(state, GATE)
    assert again and again["presentation_revision"] == revision


def test_t4_projection_names_the_execute_report_and_publish_phases():
    """§7.2.4/T4-07: the page learns why and what to resume, then it stops."""
    state = _legacy_state()
    _published(state, "direction")
    context = gate_context(state, "direction")
    state.pending_gate_context["_active"] = {
        "gate": "direction", "instance_id": context["instance_id"],
    }
    _request(state, "supp_d", target="direction")
    from backend.services.supplementary_authority import retire_for_supplement

    retire_for_supplement(
        context,
        request_id="supp_d",
        gate="direction",
        instance_id=context["instance_id"],
        presentation_revision=context["presentation_revision"],
        lineage_id="main",
    )
    projection = supplementary_resume_projection(state, "direction", context)
    assert projection["resume_reason"] == "supplementary_pending"
    assert projection["supplementary_phase"] == "execute"
    assert projection["resume_target"] == {
        "kind": "supplementary", "request_id": "supp_d",
    }
    # A live consumer owns it, so the page must not start a second one.
    assert supplementary_resume_projection(
        state, "direction", context, live=True,
    ) is None

    requests = dict(state.sandbox_state["supplementary_requests_v1"])
    requests["supp_d"]["status"] = "settled"
    state.sandbox_state = {
        **(state.sandbox_state or {}), "supplementary_requests_v1": requests,
    }
    projection = supplementary_resume_projection(state, "direction", context)
    assert projection["resume_reason"] == "supplementary_finishing"
    assert projection["supplementary_phase"] == "report"

    publish_gate_presentation(
        state, "direction", wait_seconds=-1, supplement_id="supp_d",
    )
    assert supplementary_resume_projection(
        state, "direction", gate_context(state, "direction"),
    ) is None


@pytest.mark.asyncio
async def test_t4_finish_regenerates_and_publishes_the_successor_once():
    """§7.2.3: one report, one successor, whichever caller arrives first."""
    state = _legacy_state()
    _published(state, "direction")
    context = gate_context(state, "direction")
    _request(state, "supp_d", target="direction", status="settled")
    from backend.services.supplementary_authority import retire_for_supplement

    retire_for_supplement(
        context,
        request_id="supp_d",
        gate="direction",
        instance_id=context["instance_id"],
        presentation_revision=context["presentation_revision"],
        lineage_id="main",
    )
    regenerated = []
    published = []

    async def regenerate(_state, request_id):
        regenerated.append(request_id)

    async def publish(_workflow, _state, gate, *, wait_seconds, reuse,
                      supplement_id, change_type):
        published.append((gate, reuse, supplement_id))
        publish_gate_presentation(
            _state, gate, wait_seconds=wait_seconds,
            supplement_id=supplement_id,
        )

    assert await finish_supplement_presentation(
        object(), state, "direction", "supp_d",
        wait_seconds=30, regenerate_report=regenerate, publish=publish,
    )
    assert regenerated == ["supp_d"]
    assert published == [("direction", False, "supp_d")]
    assert gate_context(state, "direction").get(REPORT_REGENERATED_FOR) == "supp_d"
    assert not await finish_supplement_presentation(
        object(), state, "direction", "supp_d",
        wait_seconds=30, regenerate_report=regenerate, publish=publish,
    )
    assert len(published) == 1 and len(regenerated) == 1


def test_t4_stop_suppresses_the_retired_request():
    """§4.3.1/T4-06b: a recorded Stop authorizes no supplementary work."""
    state = _legacy_state()
    _published(state)
    _request(state)
    _retire(state)
    context = gate_context(state, GATE)
    context["stop_recorded"] = True

    assert not supplementary_execution_authority(
        state, GATE, context, "supp_r",
    ).accepted
    assert supplementary_resume_projection(state, GATE, context) is None


@pytest.mark.asyncio
async def test_t4_supplementary_route_retires_the_display_once(monkeypatch, tmp_path):
    """§7.2.2/T4-06: admission retires in its own save; the old click is a 409."""
    state = _legacy_state()
    context = _published(state)
    identity = (context["instance_id"], context["presentation_revision"])
    path = tmp_path / "session.json"
    path.write_text(state.model_dump_json())

    events = []

    async def store(_session_id, value, *, force):
        path.write_text(value.model_dump_json())
        events.append("save")
        return True

    workflow = SimpleNamespace(
        signal_supplementary_analysis=lambda *args, **kwargs: events.append("signal"),
    )
    monkeypatch.setattr(interaction, "require_session_ownership", AsyncMock(return_value=state))
    monkeypatch.setattr(interaction, "async_save_session", store)
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "workflows", {state.id: workflow})
    owner = SimpleNamespace(state=SimpleNamespace(user_id=state.user_id))

    body = SupplementaryAnalysisRequest(
        request_text="Check the ambiguous cluster labels",
        target="round",
        gate_instance_id=identity[0],
        presentation_revision=identity[1],
        client_request_id="one-click",
    )
    response = await interaction.request_supplementary_analysis(state.id, owner, body)
    assert response.success and events == ["save", "signal"]
    request_id = response.data["request_id"]
    saved = AnalysisState.model_validate_json(path.read_bytes())
    retirement = retirement_of(gate_context(saved, GATE))
    assert retirement["request_id"] == request_id
    assert retirement["presentation_revision"] == identity[1]
    assert len(saved.round_loop.supplementary_charges) == 1
    assert not gate_context(saved, GATE).get("presentation_resolved")

    # The display that asked the question now has one result.
    with pytest.raises(HTTPException) as conflict:
        await interaction.request_supplementary_analysis(
            state.id, owner,
            SupplementaryAnalysisRequest(
                request_text="A second, different request",
                target="round",
                gate_instance_id=identity[0],
                presentation_revision=identity[1],
                client_request_id="second-click",
            ),
        )
    assert conflict.value.status_code == 409
    assert not state.round_loop.supplementary_charges[1:]

    with pytest.raises(HTTPException) as stale:
        await interaction.send_human_input(
            state.id, owner,
            HumanInputRequest(
                message="", origin="user",
                gate_instance_id=identity[0],
                presentation_revision=identity[1],
                client_request_id="old-skip-click",
            ),
        )
    assert stale.value.status_code == 409
    assert stale.value.detail == "supplementary_in_progress"


@pytest.mark.asyncio
async def test_t4_auto_resume_starts_the_exact_supplementary_consumer(monkeypatch, tmp_path):
    """§7.2.4: one automatic Resume writes the intent naming R and reconnects."""
    from backend.routes import lifecycle
    from backend.routes.lifecycle_parts import run_resume

    run_resume.bind_facade(lifecycle)
    state = _legacy_state()
    context = _published(state)
    _request(state, "supp_r")
    _retire(state)
    disk = tmp_path / "session.json"
    disk.write_text(state.model_dump_json())

    async def save(_session_id, value, *, force=False):
        disk.write_text(value.model_dump_json())
        return True

    reconnects = []

    async def notify(session_id):
        reconnects.append(session_id)

    monkeypatch.setattr(run_resume, "bindings", SimpleNamespace(
        validate_session_id=lambda _sid: None,
        require_session_ownership=AsyncMock(return_value=state),
        workflows={},
        _update_session_cache=AsyncMock(),
        async_save_session=save,
        assert_recovery_clear=lambda *_a, **_k: None,
    ))
    monkeypatch.setattr(run_resume, "is_live_runtime_continuation_safe", lambda *_: True)
    monkeypatch.setattr(run_resume, "notify_reconnect", notify)

    body = SimpleNamespace(
        supplementary_request_id="supp_r",
        gate=GATE,
        gate_instance_id=context["instance_id"],
        presentation_revision=context["presentation_revision"],
        lineage_id="main",
    )
    response = await run_resume.resume_analysis(
        state.id, SimpleNamespace(state=SimpleNamespace(user_id=state.user_id)), body,
    )
    assert response.success and response.data["needs_reconnect"] is True
    assert reconnects == [state.id]
    intent = restart_intent_of(state)
    assert intent.kind == "cold_gate_consumer"
    assert intent.supplementary_request_id == "supp_r"
    assert intent.gate == GATE
    assert state.status == TaskStatus.PAUSED
    assert AnalysisState.model_validate_json(disk.read_bytes()).status == TaskStatus.PAUSED


@pytest.mark.asyncio
async def test_t4_resume_never_answers_a_gate_that_has_no_receipt(monkeypatch, tmp_path):
    """§7.1.2/T4-03: the old live-workflow continuation branch is gone."""
    from backend.routes import lifecycle
    from backend.routes.lifecycle_parts import run_resume

    run_resume.bind_facade(lifecycle)
    state = _legacy_state()
    context = _published(state)
    disk = tmp_path / "session.json"
    disk.write_text(state.model_dump_json())

    signals = []
    workflow = SimpleNamespace(
        signal_continue=lambda *a, **k: signals.append("continue"),
        signal_annotation_confirmed=lambda *a, **k: signals.append("annotation"),
        _plan_review_event=None,
    )

    async def save(_session_id, value, *, force=False):
        disk.write_text(value.model_dump_json())
        return True

    monkeypatch.setattr(run_resume, "bindings", SimpleNamespace(
        validate_session_id=lambda _sid: None,
        require_session_ownership=AsyncMock(return_value=state),
        workflows={state.id: workflow},
        _update_session_cache=AsyncMock(),
        async_save_session=save,
        assert_recovery_clear=lambda *_a, **_k: None,
    ))
    monkeypatch.setattr(run_resume, "is_live_runtime_continuation_safe", lambda *_: True)

    response = await run_resume.resume_analysis(
        state.id, SimpleNamespace(state=SimpleNamespace(user_id=state.user_id)), None,
    )
    assert response.data["needs_decision"] is True
    assert response.data["gate_protocol"]["presentation_revision"] == context[
        "presentation_revision"
    ]
    assert signals == []
    assert state.status == TaskStatus.WAITING_INPUT
    assert not state.gate_decision_records


# ---------------------------------------------------------------------------
# §7.2.4/§7.2.5 cold restarts: the disk is the only truth (T4-07/07b/12/13/14)
# ---------------------------------------------------------------------------


@pytest.fixture
def t4_disk(monkeypatch, tmp_path):
    """A real forced save that lands in one readable session file.

    ``async_save_session``, the durable serialization and the cache stay real;
    only the bottom blocking writer is redirected so the test can reload the
    exact bytes an operator's restart would read.
    """
    from backend.services import session_store

    path = tmp_path / "session.json"
    writes: list[str] = []

    def _write(session_id: str, dumped: dict) -> None:
        writes.append(session_id)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(dumped, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    monkeypatch.setattr(session_store, "_externalize_and_write", _write)
    monkeypatch.setattr(
        session_store, "get_session_metadata_path", lambda _sid: path,
    )
    monkeypatch.setattr(
        session_store, "resolve_session_metadata_path", lambda _sid: path,
    )
    monkeypatch.setattr(
        session_store, "get_session_states", lambda _sid: tmp_path,
    )
    return path, writes


def _reload(path) -> AnalysisState:
    return AnalysisState.model_validate_json(path.read_text(encoding="utf-8"))


def _install(state) -> AnalysisState:
    """Make the reloaded object the process's owner of its own session id.

    A cold restart installs exactly one canonical owner; the intent writers
    verify that the object they mutate is still that owner.
    """
    from backend.state import sessions

    sessions[str(state.id)] = state
    return state


async def _persist(state, path) -> None:
    from backend.services import session_store

    assert await session_store.async_save_session(
        state.id, state, force=True,
    ) is True
    assert path.exists()


def _cold_workflow(state, *, save=None):
    """The real collaborate surface a cold owner needs (no agent graph)."""
    workflow = SimpleNamespace(
        session_id=str(state.id),
        _supplementary_queue=deque(),
        _continue_event=asyncio.Event(),
        _pause_landing=False,
        _pause_event=asyncio.Event(),
        _pause_transition_event=asyncio.Event(),
        _presentation_seen_markers=set(),
        _round_wake_supplement=None,
    )
    workflow._pause_event.set()

    async def sync(current, change_type, **kwargs):
        if kwargs.get("persist", True) and save is not None:
            await save(current)
        return True

    workflow._send_state_sync = sync
    return workflow


def _admit(
    state,
    request_id,
    *,
    gate=GATE,
    target="round",
    status="queued",
    retire=True,
    decision_id="",
    extra=None,
):
    """Admit one real charge and its durable request, as the route would."""
    from backend.services.lineage_visibility import current_lineage_id
    from backend.services.supplementary_authority import retire_for_supplement
    from backend.services.supplementary_budget import admit_supplementary_charge

    context = gate_context(state, gate)
    charge = admit_supplementary_charge(
        state,
        request_id=request_id,
        gate=gate,
        actor="user",
        delegated_by="user",
        gate_instance_id=str(context.get("instance_id") or ""),
        source="supplementary_route",
    )
    record = {
        "request_id": request_id,
        "target": target,
        "status": status,
        "round_number": int(state.current_round),
        "gate_instance_id": context.get("instance_id"),
        "presentation_revision": context.get("presentation_revision"),
        "client_lineage_id": current_lineage_id(state),
        "decision_id": decision_id,
        "charge_id": charge.id,
        "charge_actor": "user",
        "charge_counts_toward_budget": False,
        "budget_scope": charge.budget_scope,
        "stage": charge.stage,
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
    }
    record.update(extra or {})
    sandbox = dict(state.sandbox_state or {})
    requests = dict(sandbox.get("supplementary_requests_v1") or {})
    requests[request_id] = record
    sandbox["supplementary_requests_v1"] = requests
    state.sandbox_state = sandbox
    if retire:
        retire_for_supplement(
            context,
            request_id=request_id,
            gate=gate,
            instance_id=context.get("instance_id"),
            presentation_revision=context.get("presentation_revision"),
            lineage_id=current_lineage_id(state),
        )
    return record


def _update_request(state, request_id, **fields):
    """Rewrite one durable request record inside the session's own store."""
    sandbox = dict(state.sandbox_state or {})
    requests = dict(sandbox.get("supplementary_requests_v1") or {})
    record = dict(requests.get(request_id) or {})
    record.update(fields)
    requests[request_id] = record
    sandbox["supplementary_requests_v1"] = requests
    state.sandbox_state = sandbox
    return record


def _set_status(state, request_id, status) -> None:
    _update_request(state, request_id, status=status)


@pytest.mark.asyncio
async def test_t4_07a_cold_queued_request_is_projected_and_finishes_once(
    t4_disk,
):
    """T4-07(a): R admitted and still queued; nothing was ever executed live."""
    from backend.workflow.core_parts import initialization
    from backend.workflow.synthesis_parts import phases

    path, _writes = t4_disk
    state = _legacy_state("t4-07a")
    context = _published(state)
    _admit(state, "supp_r")
    await _persist(_install(state), path)

    # ---- the page load: a cold session, no live workflow ----
    cold = _install(_reload(path))
    projection = cold.public_gate_protocol(live=False)
    assert projection["resume_required"] is True
    assert projection["resume_reason"] == "supplementary_pending"
    assert projection["resume_target"] == {
        "kind": "supplementary", "request_id": "supp_r",
    }
    assert projection["supplementary_phase"] == "execute"

    # ---- production queue recovery ----
    workflow = _cold_workflow(cold, save=lambda current: _persist(current, path))
    workflow._state = cold
    await initialization._rebuild_supplementary_queue(workflow)
    assert list(workflow._supplementary_queue) == [("supp_r", "round")]
    assert workflow._continue_event.is_set()

    # ---- production wake arbitration: R is claimed exactly once ----
    decision = await phases._decide_round_wake(
        workflow, {"analysis_state": cold}, cold,
        waited=None, outcome="signaled",
    )
    assert decision == phases.ROUND_WAKE_SUPPLEMENTARY
    assert workflow._round_wake_supplement == "supp_r"
    claimed = _reload(path).sandbox_state["supplementary_requests_v1"]["supp_r"]
    assert claimed["executing_owner"] == (
        f"{GATE}:{context['instance_id']}:{context['presentation_revision']}"
    )
    # The queue head the execution block pops is the claimed request, once.
    assert list(workflow._supplementary_queue)[0] == ("supp_r", "round")
    assert len([item for item in workflow._supplementary_queue
                if item[0] == "supp_r"]) == 1

    # ---- R ran and settled: the terminal state now belongs to its owner ----
    _set_status(cold, "supp_r", "settled")
    await _persist(cold, path)
    decision = await phases._decide_round_wake(
        workflow, {"analysis_state": cold}, cold,
        waited=None, outcome="signaled",
    )
    assert decision == phases.ROUND_WAKE_FINISH
    assert workflow._round_wake_supplement == "supp_r"

    # ---- one shared finish tail: one successor, answerable again ----
    retired_revision = context["presentation_revision"]
    assert await phases._finish_round_supplement(
        workflow, cold, "supp_r", -1, GATE,
    ) is True
    successor = gate_context(cold, GATE)
    assert successor["presentation_supplement_id"] == "supp_r"
    assert int(successor["presentation_revision"]) > int(retired_revision)
    assert presentation_error(
        cold, GATE, origin="user",
        gate_instance_id=successor["instance_id"],
        presentation_revision=successor["presentation_revision"],
    ) == ""
    # …and only once, whichever caller arrives second.
    assert await phases._finish_round_supplement(
        workflow, cold, "supp_r", -1, GATE,
    ) is False
    assert int(gate_context(cold, GATE)["presentation_revision"]) == int(
        successor["presentation_revision"]
    )
    assert not cold.public_gate_protocol(live=False).get("resume_required")

    saved = _reload(path)
    assert len(saved.round_loop.supplementary_charges) == 1
    assert saved.round_loop.supplementary_charges[0].request_id == "supp_r"


@pytest.mark.asyncio
async def test_t4_07b_user_pause_holds_the_request_until_explicit_resume(
    monkeypatch, t4_disk,
):
    """T4-07b: the same cold request, but a Pause owns it first."""
    from backend.routes import lifecycle
    from backend.routes.lifecycle_parts import run_resume
    from backend.workflow.core_parts import initialization
    from backend.workflow.synthesis_parts import phases

    path, _writes = t4_disk
    state = _legacy_state("t4-07b")
    context = _published(state)
    _admit(state, "supp_r")
    state.status = TaskStatus.PAUSED
    state.pre_pause_status = TaskStatus.WAITING_INPUT
    await _persist(_install(state), path)

    cold = _install(_reload(path))
    reconnects: list[str] = []

    async def notify(session_id):
        reconnects.append(session_id)

    async def save(session_id, value, *, force=False):
        from backend.services import session_store

        return await session_store.async_save_session(
            session_id, value, force=True,
        )

    run_resume.bind_facade(lifecycle)
    monkeypatch.setattr(run_resume, "bindings", SimpleNamespace(
        validate_session_id=lambda _sid: None,
        require_session_ownership=AsyncMock(return_value=cold),
        workflows={},
        _update_session_cache=AsyncMock(),
        async_save_session=save,
        assert_recovery_clear=lambda *_a, **_k: None,
    ))
    monkeypatch.setattr(
        run_resume, "is_live_runtime_continuation_safe", lambda *_: True,
    )
    monkeypatch.setattr(run_resume, "notify_reconnect", notify)
    request = SimpleNamespace(state=SimpleNamespace(user_id=cold.user_id))

    # An automatic Resume may not unpause the user's hold, and it changes
    # nothing at all: R stays queued on disk.
    automatic = SimpleNamespace(
        gate=GATE,
        gate_instance_id=context["instance_id"],
        presentation_revision=context["presentation_revision"],
        lineage_id="main",
        supplementary_request_id="supp_r",
    )
    before = path.read_bytes()
    with pytest.raises(HTTPException) as paused:
        await run_resume.resume_analysis(cold.id, request, automatic)
    assert paused.value.status_code == 409
    assert paused.value.detail == "paused_explicitly"
    assert path.read_bytes() == before
    assert reconnects == []

    # An explicit Resume targets exactly the retired request.
    response = await run_resume.resume_analysis(cold.id, request, None)
    assert response.success and response.data["needs_reconnect"] is True
    assert reconnects == [cold.id]
    intent = restart_intent_of(cold)
    assert intent.kind == "cold_gate_consumer"
    assert intent.supplementary_request_id == "supp_r"
    saved = _install(_reload(path))
    assert saved.status == TaskStatus.PAUSED
    assert saved.sandbox_state["supplementary_requests_v1"]["supp_r"]["status"] == "queued"
    assert len(saved.round_loop.supplementary_charges) == 1

    # …and it completes exactly like T4-07(a): the technical PAUSED the intent
    # wrote authorizes this consumer (and only this one) to advance.
    workflow = _cold_workflow(saved, save=lambda current: _persist(current, path))
    workflow._state = saved
    await initialization._rebuild_supplementary_queue(workflow)
    assert list(workflow._supplementary_queue) == [("supp_r", "round")]
    decision = await phases._decide_round_wake(
        workflow, {"analysis_state": saved}, saved,
        waited=None, outcome="signaled",
    )
    assert decision == phases.ROUND_WAKE_SUPPLEMENTARY
    # Claiming the request is not the handoff (§6.5.2): the durable consumer
    # authority is still there, so a restart right at this point finds the one
    # request it names instead of a stranded, claimed request.
    claimed_intent = restart_intent_of(saved)
    assert claimed_intent.kind == "cold_gate_consumer"
    assert claimed_intent.supplementary_request_id == "supp_r"
    assert claimed_intent.consumed_at is None

    _set_status(saved, "supp_r", "settled")
    await _persist(saved, path)
    assert await phases._finish_round_supplement(
        workflow, saved, "supp_r", -1, GATE,
    ) is True
    reloaded = _install(_reload(path))
    # The successor is the handoff: it is published and the intent is consumed
    # in that same save, so a third restart has nothing left to start.
    assert restart_intent_of(reloaded).consumed_at is not None
    assert reloaded.status == TaskStatus.WAITING_INPUT
    assert len(reloaded.round_loop.supplementary_charges) == 1
    successor = gate_context(reloaded, GATE)
    assert successor["presentation_supplement_id"] == "supp_r"
    assert presentation_error(
        reloaded, GATE, origin="user",
        gate_instance_id=successor["instance_id"],
        presentation_revision=successor["presentation_revision"],
    ) == ""
    assert await phases._finish_round_supplement(
        workflow, saved, "supp_r", -1, GATE,
    ) is False


@pytest.mark.asyncio
async def test_t4_07b2_execution_interrupted_on_disk_is_finished_not_stranded(
    monkeypatch, t4_disk,
):
    """A request claimed just before the crash re-enters the gate's finish.

    The durable ``executing_owner`` claim was written before any work started,
    so a restart must be able to take its own request back; without a resumable
    executor checkpoint the request is terminal, and the gate publishes its one
    successor instead of executing or stranding it.
    """
    from backend.services.supplementary_authority import mark_executing_owner
    from backend.workflow.core_parts import initialization
    from backend.workflow.synthesis_parts import phases

    path, _writes = t4_disk
    monkeypatch.setattr(
        "backend.config.get_session_states", lambda _sid: path.parent,
        raising=False,
    )
    state = _legacy_state("t4-07b2")
    context = _published(state)
    _admit(state, "supp_x", status="running")
    _update_request(
        state, "supp_x",
        executing_owner=(
            f"{GATE}:{context['instance_id']}:{context['presentation_revision']}"
        ),
    )
    await _persist(_install(state), path)

    cold = _install(_reload(path))
    cold_context = gate_context(cold, GATE)
    # The same display may take its own claim back after the restart.
    assert mark_executing_owner(cold, GATE, cold_context, "supp_x") is True

    workflow = _cold_workflow(cold, save=lambda current: _persist(current, path))
    workflow._state = cold
    await initialization._rebuild_supplementary_queue(workflow)
    assert list(workflow._supplementary_queue) == []
    interrupted = cold.sandbox_state["supplementary_requests_v1"]["supp_x"]
    assert interrupted["status"] == "failed"

    decision = await phases._decide_round_wake(
        workflow, {"analysis_state": cold}, cold,
        waited=None, outcome="signaled",
    )
    assert decision == phases.ROUND_WAKE_FINISH
    assert await phases._finish_round_supplement(
        workflow, cold, "supp_x", -1, GATE,
    ) is True
    final = _reload(path)
    successor = gate_context(final, GATE)
    assert successor["presentation_supplement_id"] == "supp_x"
    assert len(final.round_loop.supplementary_charges) == 1


@pytest.mark.asyncio
async def test_t4_07b2_a_scoped_executor_checkpoint_resumes_the_claim(
    monkeypatch, t4_disk,
):
    """The same claimed request, this time with a resumable continuation.

    The sibling test above covers the crash with nothing to resume from: the
    request becomes terminal and the gate publishes its one successor.  With a
    valid *scoped* executor checkpoint the restart must re-enter the request
    instead: the durable claim is re-affirmed, the queue holds it exactly once,
    and the shared finish tail then publishes its successor when it settles.
    """
    from backend.services.supplementary_authority import mark_executing_owner
    from backend.workflow.core_parts import initialization
    from backend.workflow.synthesis_parts import phases

    path, _writes = t4_disk
    monkeypatch.setattr(
        "backend.config.get_session_states", lambda _sid: path.parent,
        raising=False,
    )
    state = _legacy_state("t4-07b2-scoped")
    context = _published(state)
    marker = (
        f"{GATE}:{context['instance_id']}:{context['presentation_revision']}"
    )
    checkpoint_name = "executor_checkpoint_t4_07b2_scoped_supp_y.json"
    _admit(state, "supp_y", status="running")
    _update_request(
        state, "supp_y",
        executing_owner=marker,
        executor_checkpoint_name=checkpoint_name,
    )
    await _persist(_install(state), path)

    # The executor's own on-disk shape: run kind, owning request, scope digest,
    # and not completed.
    (path.parent / checkpoint_name).write_text(json.dumps({
        "run_kind": "supplementary",
        "supplementary_request_id": "supp_y",
        "session_id": str(state.id),
        "supplementary_scope_id": "scope_supp_y",
        "_scope_digest": "scope-digest-supp-y",
        "completed": False,
        "executor_position": {"step_index": 2},
    }), encoding="utf-8")
    # The state directory's file-naming convention belongs to the executor, not
    # to this test; every payload check below is still the production one.
    monkeypatch.setattr(
        "backend.agents.bioinformatics.executor_checkpoint."
        "is_executor_checkpoint_name",
        lambda name, session_id=None: str(name) == checkpoint_name,
    )

    cold = _install(_reload(path))
    cold_context = gate_context(cold, GATE)
    assert mark_executing_owner(cold, GATE, cold_context, "supp_y") is True

    workflow = _cold_workflow(cold, save=lambda current: _persist(current, path))
    workflow._state = cold
    await initialization._rebuild_supplementary_queue(workflow)
    assert list(workflow._supplementary_queue) == [("supp_y", "round")]
    assert workflow._continue_event.is_set()
    resumed = cold.sandbox_state["supplementary_requests_v1"]["supp_y"]
    assert resumed["status"] == "running"
    assert resumed["executor_checkpoint_name"] == checkpoint_name
    assert executing_owner(resumed) == marker

    decision = await phases._decide_round_wake(
        workflow, {"analysis_state": cold}, cold,
        waited=None, outcome="signaled",
    )
    assert decision == phases.ROUND_WAKE_SUPPLEMENTARY
    assert workflow._round_wake_supplement == "supp_y"
    claimed = _reload(path).sandbox_state["supplementary_requests_v1"]["supp_y"]
    assert executing_owner(claimed) == marker
    assert len(_reload(path).round_loop.supplementary_charges) == 1

    _set_status(cold, "supp_y", "settled")
    await _persist(cold, path)
    assert await phases._finish_round_supplement(
        workflow, cold, "supp_y", -1, GATE,
    ) is True
    final = _reload(path)
    successor = gate_context(final, GATE)
    assert successor["presentation_supplement_id"] == "supp_y"
    assert int(successor["presentation_revision"]) > int(
        context["presentation_revision"]
    )
    assert presentation_error(
        final, GATE, origin="user",
        gate_instance_id=successor["instance_id"],
        presentation_revision=successor["presentation_revision"],
    ) == ""
    assert len(final.round_loop.supplementary_charges) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,pre_regenerated,expected_phase",
    [
        ("settled", False, "report"),
        ("settled", True, "publish"),
        ("budget_blocked", False, "publish"),
        ("failed", False, "report"),
    ],
)
async def test_t4_07c_terminal_direction_request_finishes_with_one_report(
    monkeypatch, t4_disk, status, pre_regenerated, expected_phase,
):
    """T4-07(c): only the successor (and the report) is left; both happen once."""
    from backend.workflow.synthesis_parts import phases

    path, _writes = t4_disk
    state = _legacy_state(f"t4-07c-{status}-{pre_regenerated}")
    context = _published(state, "direction", wait=30)
    _admit(state, "supp_d", gate="direction", target="direction", status=status)
    if pre_regenerated:
        context[REPORT_REGENERATED_FOR] = "supp_d"
    await _persist(_install(state), path)

    cold = _install(_reload(path))
    cold_context = dict(gate_context(cold, "direction"))
    projection = supplementary_resume_projection(cold, "direction", cold_context)
    assert projection["resume_reason"] == "supplementary_finishing"
    assert projection["supplementary_phase"] == expected_phase

    regenerated: list[str] = []

    async def regenerate(_workflow, _state, request_id, _wait_seconds):
        regenerated.append(request_id)

    monkeypatch.setattr(phases, "_regenerate_supplement_report", regenerate)
    workflow = _cold_workflow(cold, save=lambda current: _persist(current, path))
    # ``cold_context`` *is* the live dict the finish publishes into; capture the
    # retired revision now so the successor is compared against what the user
    # was actually shown, not against the successor's own value.
    retired_revision = cold_context["presentation_revision"]

    assert await phases._finish_round_supplement(
        workflow, cold, "supp_d", 30, "direction",
    ) is True
    assert await phases._finish_round_supplement(
        workflow, cold, "supp_d", 30, "direction",
    ) is False

    # At most one regeneration for this request, whichever entry point ran.
    assert regenerated == ([] if expected_phase == "publish" else ["supp_d"])
    successor = gate_context(cold, "direction")
    assert successor["presentation_supplement_id"] == "supp_d"
    assert int(successor["presentation_revision"]) > int(retired_revision)
    assert presentation_error(
        cold, "direction", origin="user",
        gate_instance_id=successor["instance_id"],
        presentation_revision=successor["presentation_revision"],
    ) == ""
    saved = _reload(path)
    assert len(saved.round_loop.supplementary_charges) == 1


@pytest.mark.asyncio
async def test_t4_12_legacy_archive_binds_its_unique_request_and_runs_it_once(
    monkeypatch, t4_disk,
):
    """T4-12: the 94a101f9 shape — one queued request, no retirement record."""
    from backend.routes import lifecycle
    from backend.routes.lifecycle_parts import run_resume
    from backend.workflow.core_parts import initialization
    from backend.workflow.synthesis_parts import phases

    path, _writes = t4_disk
    state = _legacy_state("t4-12")
    context = _published(state)
    _admit(state, "supp_old", retire=False)
    await _persist(_install(state), path)

    cold = _install(_reload(path))
    cold_context = gate_context(cold, GATE)
    assert retirement_of(cold_context) is None
    assert legacy_candidates(cold, GATE, cold_context) == ["supp_old"]

    projection = cold.public_gate_protocol(live=False)
    assert projection["resume_required"] is True
    assert projection["resume_reason"] == "supplementary_pending"
    assert projection["resume_target"] == {
        "kind": "supplementary", "request_id": "supp_old",
    }

    # One forced save writes the migrated retirement for the current display.
    bound = bind_legacy_retirement(
        cold, GATE, context=cold_context, request_id="supp_old",
    )
    assert bound is not None
    assert bound["migrated"] is True
    assert bound["request_id"] == "supp_old"
    assert bound["presentation_revision"] == cold_context["presentation_revision"]
    assert bound["lineage_id"] == "main"
    again = bind_legacy_retirement(cold, GATE, context=cold_context)
    assert again is not None and again["retired_at"] == bound["retired_at"]

    # ---- the page's one automatic Resume names that request ----
    reconnects: list[str] = []

    async def notify(session_id):
        reconnects.append(session_id)

    async def save(session_id, value, *, force=False):
        from backend.services import session_store

        return await session_store.async_save_session(
            session_id, value, force=True,
        )

    run_resume.bind_facade(lifecycle)
    monkeypatch.setattr(run_resume, "bindings", SimpleNamespace(
        validate_session_id=lambda _sid: None,
        require_session_ownership=AsyncMock(return_value=cold),
        workflows={},
        _update_session_cache=AsyncMock(),
        async_save_session=save,
        assert_recovery_clear=lambda *_a, **_k: None,
    ))
    monkeypatch.setattr(
        run_resume, "is_live_runtime_continuation_safe", lambda *_: True,
    )
    monkeypatch.setattr(run_resume, "notify_reconnect", notify)
    automatic = SimpleNamespace(
        gate=GATE,
        gate_instance_id=context["instance_id"],
        presentation_revision=context["presentation_revision"],
        lineage_id="main",
        supplementary_request_id="supp_old",
    )
    response = await run_resume.resume_analysis(
        cold.id, SimpleNamespace(state=SimpleNamespace(user_id=cold.user_id)),
        automatic,
    )
    assert response.success and response.data["needs_reconnect"] is True
    assert reconnects == [cold.id]
    assert restart_intent_of(cold).supplementary_request_id == "supp_old"
    migrated = _reload(path).pending_gate_context[GATE]
    assert migrated["retired_for_supplement"]["request_id"] == "supp_old"
    assert migrated["retired_for_supplement"]["migrated"] is True

    # ---- queue recovery, the claim, and the one shared finish tail ----
    resumed = _install(_reload(path))
    workflow = _cold_workflow(resumed, save=lambda current: _persist(current, path))
    workflow._state = resumed
    await initialization._rebuild_supplementary_queue(workflow)
    assert list(workflow._supplementary_queue) == [("supp_old", "round")]
    decision = await phases._decide_round_wake(
        workflow, {"analysis_state": resumed}, resumed,
        waited=None, outcome="signaled",
    )
    assert decision == phases.ROUND_WAKE_SUPPLEMENTARY
    executing = _reload(path).sandbox_state["supplementary_requests_v1"]["supp_old"]
    assert executing_owner(executing) == (
        f"{GATE}:{context['instance_id']}:{context['presentation_revision']}"
    )
    # The claim did not spend the authority the automatic Resume committed.
    assert restart_intent_of(resumed).consumed_at is None

    _set_status(resumed, "supp_old", "settled")
    await _persist(resumed, path)
    assert await phases._finish_round_supplement(
        workflow, resumed, "supp_old", -1, GATE,
    ) is True
    final = _reload(path)
    assert restart_intent_of(final).consumed_at is not None
    successor = gate_context(final, GATE)
    assert successor["instance_id"] == context["instance_id"]
    assert successor["presentation_supplement_id"] == "supp_old"
    assert presentation_error(
        final, GATE, origin="user",
        gate_instance_id=successor["instance_id"],
        presentation_revision=successor["presentation_revision"],
    ) == ""
    # One question was asked, one request was admitted, one charge exists: a
    # restart replays the request, it does not ask the user again.
    assert final.escalations == []
    assert len(final.round_loop.supplementary_charges) == 1


@pytest.mark.asyncio
async def test_t4_12_two_matching_old_requests_bind_and_execute_nothing(
    monkeypatch,
):
    """T4-12 (second half): an ambiguous archive is left to the user."""
    from backend.workflow.synthesis_parts import phases

    state = _legacy_state("t4-12-ambiguous")
    context = _published(state)
    _admit(state, "supp_a", retire=False)
    _admit(state, "supp_b", retire=False)
    cold = AnalysisState.model_validate_json(state.model_dump_json())
    cold_context = gate_context(cold, GATE)

    assert legacy_candidates(cold, GATE, cold_context) == ["supp_a", "supp_b"]
    assert bind_legacy_retirement(cold, GATE, context=cold_context) is None
    assert retirement_of(gate_context(cold, GATE)) is None
    assert supplementary_resume_projection(cold, GATE, cold_context) is None
    refused = supplementary_execution_authority(cold, GATE, cold_context, "supp_a")
    assert not refused.accepted and refused.reason == "ambiguous_match"

    workflow = _cold_workflow(cold)
    workflow._state = cold
    workflow._supplementary_queue.append(("supp_a", "round"))
    decision = await phases._decide_round_wake(
        workflow, {"analysis_state": cold}, cold,
        waited=None, outcome="signaled",
    )
    assert decision == phases.ROUND_WAKE_REWAIT
    assert list(workflow._supplementary_queue) == []
    record = cold.sandbox_state["supplementary_requests_v1"]["supp_a"]
    assert executing_owner(record) == ""
    assert gate_context(cold, GATE)["presentation_revision"] == (
        cold_context["presentation_revision"]
    )
    # The gate still waits for the user on the display it published.
    assert presentation_error(
        cold, GATE, origin="user",
        gate_instance_id=cold_context["instance_id"],
        presentation_revision=cold_context["presentation_revision"],
    ) == ""


@pytest.mark.asyncio
async def test_t4_13_tiered_cop_i_supplement_recovers_without_a_new_charge(
    monkeypatch,
):
    """T4-13: a co-PI admission with a decision and a charge survives a restart."""
    from backend.services.gate_actions import apply_gate_action
    from backend.services.supplementary_budget import ensure_request_admission
    from backend.workflow.gate_recovery import (
        needs_cold_gate_owner, pending_gate_supplementary,
    )

    state = AnalysisState(
        id="t4-13", user_id="owner", current_round=3,
        status=TaskStatus.RUNNING,
        plan_format="text",
        research_mandate=ResearchMandate(objective="x", autonomy="tiered"),
    )
    state.lifecycle_generation = 1
    begin_gate_context(state, "round_acceptance", round_number=3, stage="round")
    bind_gate_mandate(state, "round_acceptance")
    result = apply_gate_action(
        state, "round_acceptance",
        {"action": "supplementary", "request_text": "Recheck the batch labels"},
        actor="co_pi",
        decision_id=None,
    )
    request_id = str(result.supplementary_request_id)
    assert request_id

    # ---- restart: only the saved file survives ----
    cold = AnalysisState.model_validate_json(state.model_dump_json())
    context = gate_context(cold, "round_acceptance")
    charges = list(cold.round_loop.supplementary_charges)
    assert len(charges) == 1 and charges[0].request_id == request_id

    recovered = pending_gate_supplementary(cold, "round_acceptance", context)
    assert [key for key, _record in recovered] == [request_id]
    assert needs_cold_gate_owner(cold, None)

    # The recovered request is bound to the charge it was admitted under: no
    # second model decision and no second charge.
    record = dict(cold.sandbox_state["supplementary_requests_v1"][request_id])
    reused = ensure_request_admission(cold, record)
    assert reused.id == charges[0].id
    assert record["charge_id"] == charges[0].id
    assert len(cold.round_loop.supplementary_charges) == 1
    # There is no open user question for it: the gate owns the recovery.
    assert not any(row.status == "open" for row in cold.escalations)


@pytest.mark.asyncio
async def test_t4_14_same_gate_on_another_lineage_is_refused_and_never_runs(
    monkeypatch,
):
    """T4-14: every evidence path fails for a sibling branch's request."""
    state = _legacy_state("t4-14")
    context = _published(state)
    _admit(
        state, "supp_branch", retire=False,
        extra={"client_lineage_id": "restored-branch"},
    )
    assert legacy_candidates(state, GATE, context) == []
    assert supplementary_resume_projection(state, GATE, context) is None
    verdict = supplementary_execution_authority(
        state, GATE, context, "supp_branch",
    )
    assert not verdict.accepted
    assert verdict.reason == "no_matching_evidence"

    # The production queue rebuild applies the existing rule: the request is
    # marked failed and routed nowhere, the display is untouched.
    from backend.services import session_store
    from backend.workflow.core_parts import initialization

    saves: list[str] = []

    async def save(session_id, value, *, force=False):
        saves.append(session_id)
        return True

    monkeypatch.setattr(session_store, "async_save_session", save)
    workflow = _cold_workflow(state)
    workflow._state = state
    await initialization._rebuild_supplementary_queue(workflow)

    assert list(workflow._supplementary_queue) == []
    assert not workflow._continue_event.is_set()
    record = state.sandbox_state["supplementary_requests_v1"]["supp_branch"]
    assert record["status"] == "failed"
    assert executing_owner(record) == ""
    assert saves == [state.id]
    assert int(gate_context(state, GATE)["presentation_revision"]) == int(
        context["presentation_revision"]
    )
