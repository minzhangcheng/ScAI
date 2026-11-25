"""T4 plan §7.1/§7.2: skip receipts and the legacy supplementary owner.

These drive the production seams: the real supplementary route, the real
presentation/receipt API, the real retirement/authority service, the real
``/resume`` handler and a real JSON session file.  Only session ownership, the
workflow signal sink and the save writer are stood in, because a live agent
graph is not part of the acceptance contract for these rules.
"""
from __future__ import annotations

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
    REPORT_REGENERATED_FOR, bind_legacy_retirement, legacy_candidates,
    presentation_retired, retirement_of, supplementary_execution_authority,
    supplementary_resume_projection, finish_supplement_presentation,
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
