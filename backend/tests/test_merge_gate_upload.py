"""Merge-blocking fixes: M1 final-round reconnect and M4 upload name ownership.

Both contracts are about *ordering*, so these tests drive the real shared entry
points -- ``connection_start_action`` (WebSocket and headless) and the upload
routes -- instead of private helpers.  The M1 fixtures are real round gates
(built with the same gate/decision services the workflow uses) at the final
round with enough results, which is exactly the state that used to be
misclassified as "report only".
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi import HTTPException

from backend.models.schemas import (
    AnalysisPhase,
    AnalysisState,
    DataFile,
    ResearchMandate,
    RoundResult,
    TaskStatus,
)
from backend.routes import upload as upload_routes
from backend.services import upload_records
from backend.services.escalations import build_safe_escalation, enqueue_escalation
from backend.services.gate_decisions import (
    begin_gate_context,
    bind_gate_mandate,
    gate_context,
    mark_gate_protocol_ready,
    publish_gate_presentation,
)
from backend.services.restart_intent import connection_start_action
from backend.tests.test_round3_batch_serialization import session_disk  # noqa: F401
from backend.tests.test_upload_idempotency_records import (
    _configure,
    _crashed_record,
    _data_path,
    _digest,
    _request,
    _upload_data,
    _upload_generic,
)


# ---------------------------------------------------------------------------
# M1: an unfinished final-round gate wins over the round-count report guess
# ---------------------------------------------------------------------------


def _final_round_state(
    *,
    autonomy: str,
    state_id: str,
    gate: str = "round_acceptance",
    status: TaskStatus = TaskStatus.WAITING_INPUT,
    round_number: int = 3,
    with_gate: bool = True,
) -> tuple[AnalysisState, object | None]:
    """A real last-round gate with the last round's results already retained."""
    state = AnalysisState(
        id=state_id,
        user_id="owner",
        current_round=round_number,
        max_rounds=round_number,
        analysis_phase=AnalysisPhase.INNOVATION,
        status=status,
        plan_format="text",
        round_wait_seconds=-1,
        round_results=[
            RoundResult(round_number=index + 1)
            for index in range(round_number)
        ],
        research_mandate=ResearchMandate(objective="x", autonomy=autonomy),
    )
    if not with_gate:
        return state, None
    begin_gate_context(state, gate, round_number=round_number, stage="round")
    bind_gate_mandate(state, gate, mandate=state.research_mandate)
    row = build_safe_escalation(
        state,
        gate,
        reason="merge_gate",
        recommendation={"action": "continue"},
        mandate=state.research_mandate,
        context=gate_context(state, gate),
        why_asking="Continue the round with the stored results?",
    )
    row = enqueue_escalation(state, row)
    publish_gate_presentation(state, gate, wait_seconds=-1)
    mark_gate_protocol_ready(
        state,
        gate,
        ready=True,
        escalation_id=row.id,
        question_revision=row.question_revision,
        instance_id=row.gate_instance_id,
    )
    return state, row


def _record_pending_round_answer(state: AnalysisState) -> None:
    """Record the click the answer route persists before a consumer applies it."""
    from backend.services.gate_receipts import answer_digest, record_pending_answer

    context = gate_context(state, "round_acceptance")
    state.pending_human_input = "keep going"
    record_pending_answer(
        state,
        "round_acceptance",
        instance_id=context["instance_id"],
        presentation_revision=context["presentation_revision"],
        digest=answer_digest(text=state.pending_human_input),
        text=state.pending_human_input,
        actor="user",
        client_request_id="merge-m1-receipt",
    )


@pytest.mark.parametrize("autonomy", ["manual", "tiered"])
def test_final_round_nonlegacy_gate_resumes_its_owner_before_report(autonomy):
    state, _row = _final_round_state(
        autonomy=autonomy, state_id=f"m1-{autonomy}-final",
    )
    assert connection_start_action(state) == "resume"


def test_final_round_legacy_gate_stays_on_screen():
    state, _row = _final_round_state(
        autonomy="legacy", state_id="m1-legacy-final",
    )
    assert connection_start_action(state) == "hold"


@pytest.mark.asyncio
async def test_final_round_legacy_receipt_holds_until_resume_arms_the_consumer():
    state, _row = _final_round_state(
        autonomy="legacy", state_id="m1-legacy-receipt",
    )
    from backend.services.restart_intent import arm_restart_intent

    _record_pending_round_answer(state)
    state = AnalysisState.model_validate_json(state.model_dump_json())
    assert connection_start_action(state) == "hold"
    context = gate_context(state, "round_acceptance")
    await arm_restart_intent(state, "cold_answer_redrive", gate="round_acceptance",
                             instance_id=context["instance_id"])
    assert connection_start_action(state) == "resume"


def test_completed_final_gate_in_waiting_session_resumes_checkpoint():
    state, row = _final_round_state(
        autonomy="manual", state_id="m1-completed-gate",
    )
    context = gate_context(state, "round_acceptance")
    context.update(terminal_recorded=True, presentation_resolved=True)
    row.status = "answered"
    row.resolution_phase = "consumed"
    assert connection_start_action(state) == "resume"


@pytest.mark.parametrize('live_autonomy,expected', (
    ('legacy', 'hold'),
    ('manual', 'resume'),
    ('tiered', 'resume'),
))
@pytest.mark.parametrize('status', (
    TaskStatus.WAITING_INPUT,
    TaskStatus.WAITING_ANNOTATION,
))
def test_absent_gate_pointer_falls_back_to_the_current_mandate(
    status, live_autonomy, expected,
):
    state, _row = _final_round_state(
        autonomy=live_autonomy,
        state_id=f'm1-absent-{status.name}-{live_autonomy}',
        status=status,
        with_gate=False,
    )
    assert connection_start_action(state) == expected


def test_final_round_without_an_open_gate_generates_the_report():
    state, _row = _final_round_state(
        autonomy="manual", state_id="m1-report-control", with_gate=False, status=TaskStatus.GENERATING_REPORT,
    )
    assert connection_start_action(state) == "report_only"


def test_explicit_finalize_outranks_an_open_gate():
    state, _row = _final_round_state(
        autonomy="manual", state_id="m1-explicit-finalize",
    )
    state.final_report_requested = True
    assert connection_start_action(state) == "report_only"


def test_species_prompt_resume_entry_is_preserved():
    state = AnalysisState(
        id="m1-species-prompt",
        user_id="owner",
        current_round=1,
        status=TaskStatus.WAITING_SPECIES_INPUT,
        plan_format="text",
        species_input_info={
            "prompt_id": "species-prompt",
            "source": "pi_inference",
            "round": 1,
            "attempt": 1,
            "context": "Which species is this?",
            "suggestions": ["Mus musculus"],
        },
    )
    assert connection_start_action(state) == "resume"


# ---------------------------------------------------------------------------
# M4: only the request that owns a final path may publish or receive it
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_no_id_data_upload_refuses_a_claimed_name_before_publish(
    monkeypatch, tmp_path,
):
    """Breakpoint 1: the claim exists, no bytes have been published yet."""
    state = AnalysisState(id="m4-no-id-claim", user_id="owner")
    uploads = _configure(monkeypatch, tmp_path, state)
    final = _data_path(uploads)
    final.parent.mkdir(parents=True)
    _crashed_record(
        uploads,
        final,
        "m4-claim-owner",
        state_name=upload_records.STATE_PUBLISHING,
    )

    with pytest.raises(HTTPException) as raised:
        await _upload_data(state)

    assert raised.value.status_code == 409
    assert not final.exists()
    assert state.data_files == []
    assert upload_records.read_record(
        uploads, "m4-claim-owner",
    )["state"] == upload_records.STATE_PUBLISHING


@pytest.mark.asyncio
async def test_no_id_generic_upload_refuses_a_claimed_name(
    monkeypatch, tmp_path,
):
    state = AnalysisState(id="m4-no-id-generic-claim", user_id="owner")
    uploads = _configure(monkeypatch, tmp_path, state)
    final = uploads / "files" / "notes.txt"
    final.parent.mkdir(parents=True)
    upload_records.write_record(
        uploads,
        "m4-generic-claim",
        {
            "endpoint": upload_records.ENDPOINT_GENERIC,
            "state": upload_records.STATE_PUBLISHING,
            "final_path": str(final),
            "staging_path": "",
            "file_id": "",
            "metadata": upload_records.generic_metadata(
                filename="notes.txt",
                size=len(b"notes"),
                sha256=_digest(b"notes"),
            ),
        },
    )

    with pytest.raises(HTTPException) as raised:
        await _upload_generic(state)

    assert raised.value.status_code == 409
    assert not final.exists()
    assert state.generic_upload_receipts == []


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [b"payload", b"different"])
async def test_published_record_without_receipt_admits_only_its_owner(
    monkeypatch, tmp_path, payload,
):
    """Breakpoint 3: bytes and record are published, the session receipt is not."""
    state = AnalysisState(id="m4-published-record", user_id="owner")
    uploads = _configure(monkeypatch, tmp_path, state)
    final = _data_path(uploads)
    final.parent.mkdir(parents=True)
    final.write_bytes(b"payload")
    record = _crashed_record(
        uploads,
        final,
        "m4-published-owner",
        state_name=upload_records.STATE_PUBLISHED,
    )

    for competitor in ("m4-other-id", None):
        with pytest.raises(HTTPException) as raised:
            await _upload_data(
                state, client_upload_id=competitor, payload=payload,
            )
        assert raised.value.status_code == 409

    assert final.read_bytes() == b"payload"
    assert state.data_files == []
    assert upload_records.read_record(
        uploads, "m4-published-owner",
    )["state"] == upload_records.STATE_PUBLISHED

    if payload != b"payload":
        with pytest.raises(HTTPException) as raised:
            await _upload_data(
                state, client_upload_id="m4-published-owner", payload=payload,
            )
        assert raised.value.status_code == 409
        assert final.read_bytes() == b"payload"
        assert state.data_files == []
        return

    replayed = await _upload_data(
        state, client_upload_id="m4-published-owner",
    )
    assert replayed.success is True
    assert replayed.data["file_id"] == record["file_id"]
    assert [item.id for item in state.data_files] == [record["file_id"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("client_upload_id", [None, "m4-file-competitor"])
async def test_published_bytes_of_a_claim_cannot_be_adopted_by_another_request(
    monkeypatch, tmp_path, client_upload_id,
):
    """Breakpoint 2: bytes are published, the record is still ``publishing``."""
    state = AnalysisState(id="m4-published-bytes", user_id="owner")
    uploads = _configure(monkeypatch, tmp_path, state)
    final = _data_path(uploads)
    final.parent.mkdir(parents=True)
    final.write_bytes(b"payload")
    _crashed_record(
        uploads,
        final,
        "m4-file-owner",
        state_name=upload_records.STATE_PUBLISHING,
    )

    with pytest.raises(HTTPException) as raised:
        await _upload_data(state, client_upload_id=client_upload_id)

    assert raised.value.status_code == 409
    assert state.data_files == []

    owner = await _upload_data(state, client_upload_id="m4-file-owner")
    assert owner.success is True
    assert owner.data["file_id"] == "crashed-file"
    assert final.read_bytes() == b"payload"
    assert [item.id for item in state.data_files] == ["crashed-file"]


@pytest.mark.asyncio
async def test_named_replay_refuses_a_path_claimed_by_another_id(
    monkeypatch, tmp_path,
):
    """A retry with an id only ever reuses the record that id itself owns."""
    state = AnalysisState(id="m4-foreign-claim", user_id="owner")
    uploads = _configure(monkeypatch, tmp_path, state)
    final = _data_path(uploads)
    final.parent.mkdir(parents=True)
    final.write_bytes(b"payload")
    state.data_files.append(DataFile(
        id="m4-own-receipt",
        filename="sample.csv",
        file_path=str(final),
        section="pathology",
        data_type="image",
        client_upload_id="m4-own-id",
    ))
    _crashed_record(
        uploads,
        final,
        "m4-foreign-owner",
        state_name=upload_records.STATE_PUBLISHED,
    )

    with pytest.raises(HTTPException) as raised:
        await _upload_data(state, client_upload_id="m4-own-id")

    assert raised.value.status_code == 409
    assert [item.id for item in state.data_files] == ["m4-own-receipt"]


def _write_filler_records(root: Path, count: int) -> None:
    directory = upload_records.record_dir(root)
    directory.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        (directory / f"{index:08d}.json").write_text(
            json.dumps({
                "client_upload_id": f"filler-{index}",
                "final_path": str(root / "elsewhere" / f"{index}.csv"),
                "state": upload_records.STATE_PUBLISHED,
            }),
            encoding="utf-8",
        )


@pytest.mark.asyncio
async def test_no_id_upload_sees_a_claim_beyond_the_legacy_scan_bound(
    monkeypatch, tmp_path,
):
    state = AnalysisState(id="m4-late-route-claim", user_id="owner")
    uploads = _configure(monkeypatch, tmp_path, state)
    final = _data_path(uploads)
    final.parent.mkdir(parents=True)
    _write_filler_records(uploads, 4096)
    upload_records.write_record(
        uploads,
        "late-route-claim",
        {
            "endpoint": upload_records.ENDPOINT_DATA,
            "state": upload_records.STATE_PUBLISHING,
            "final_path": str(final),
            "staging_path": "",
            "file_id": "late-route",
            "metadata": upload_records.data_metadata(
                filename="sample.csv",
                size=len(b"payload"),
                sha256=_digest(b"payload"),
                section="pathology",
                data_type="image",
                group_id=None,
                sample_number=None,
            ),
        },
    )
    upload_records.record_path(uploads, "late-route-claim").rename(
        upload_records.record_dir(uploads) / "zzzz-late-route-claim.json"
    )

    with pytest.raises(HTTPException) as raised:
        await _upload_data(state)

    assert raised.value.status_code == 409
    assert not final.exists()
    assert state.data_files == []


async def _ready_chunked_upload(
    monkeypatch, tmp_path, session_id: str, *,
    filename: str = "counts.bin", file_type: str = "biochemistry",
):
    from backend.utils.upload import ChunkedUploadManager

    manager = ChunkedUploadManager(tmp_path / "chunks", chunk_size=4)
    upload_id = await manager.init_upload(
        session_id, filename, 4, 1, file_type,
    )
    assert (await manager.save_chunk(
        upload_id, 0, b"data", session_id=session_id,
    ))["success"]
    state = AnalysisState(id=session_id, user_id="owner")
    uploads = _configure(monkeypatch, tmp_path, state)
    monkeypatch.setattr("backend.services.upload.upload_manager", manager)
    monkeypatch.setattr(upload_routes, "assert_generation_writable", lambda *_: None)
    return state, uploads, upload_id


@pytest.mark.asyncio
async def test_chunked_completion_refuses_a_path_registered_by_another_upload(
    monkeypatch, tmp_path,
):
    session_id = "m4-chunk-registered"
    state, uploads, upload_id = await _ready_chunked_upload(
        monkeypatch, tmp_path, session_id,
    )
    final = uploads / "biochemistry" / "counts.bin"
    state.data_files.append(DataFile(
        id="some-other-upload",
        filename="counts.bin",
        file_path=str(final),
        section="biochemistry",
        data_type="file",
    ))

    with pytest.raises(HTTPException) as raised:
        await upload_routes.complete_chunked_upload(
            session_id, upload_id, _request(), group=None,
        )

    assert raised.value.status_code == 409
    assert not final.exists()
    assert upload_records.read_record(uploads, f"chunk:{upload_id}") is None


@pytest.mark.asyncio
async def test_chunked_completion_refuses_a_legacy_file_without_a_record(
    monkeypatch, tmp_path,
):
    session_id = "m4-chunk-legacy-file"
    _state, uploads, upload_id = await _ready_chunked_upload(
        monkeypatch, tmp_path, session_id,
    )
    final = uploads / "biochemistry" / "counts.bin"
    final.parent.mkdir(parents=True)
    final.write_bytes(b"legacy")

    with pytest.raises(HTTPException) as raised:
        await upload_routes.complete_chunked_upload(
            session_id, upload_id, _request(), group=None,
        )

    assert raised.value.status_code == 400
    assert final.read_bytes() == b"legacy"
    assert upload_records.read_record(uploads, f"chunk:{upload_id}") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("stale_gate,old_round", [("plan_review", 3), ("round_acceptance", 2)])
@pytest.mark.parametrize("mode", ["legacy", "manual", "tiered"])
async def test_unpublished_final_round_reaches_its_gate(monkeypatch, session_disk, mode, stale_gate, old_round):
    from backend.routes import interaction
    from backend.tests.test_phase1_cold_gate_recovery import _compile, _workflow
    from backend.tests.test_t6_route_receipts_cold_report import _bind_routes, _request
    from backend.state import sessions

    state, _ = _final_round_state(autonomy=mode, state_id="missing-final-display", with_gate=False)
    context = begin_gate_context(state, stale_gate, round_number=old_round, stage="innovation")
    context.update(presentation_resolved=True, terminal_recorded=True)
    state = AnalysisState.model_validate_json(state.model_dump_json())
    monkeypatch.setitem(sessions, state.id, state)
    if mode == "legacy":
        from backend.models.api_requests import HumanInputRequest
        assert connection_start_action(state) == "hold"
        _bind_routes(monkeypatch, state.id)
        response = await interaction.prepare_gate_presentation_route(state.id, _request(state))
        assert response.data["gate"] == "round_acceptance" and response.data["prepared"]
        current = gate_context(state, "round_acceptance")
        assert current["instance_id"] != context["instance_id"]
        answer = await interaction.send_human_input(state.id, _request(state), HumanInputRequest(
            origin="user", message="Extend the round", gate_instance_id=current["instance_id"],
            presentation_revision=current["presentation_revision"], client_request_id="next-round",
        ))
        assert answer.data["resume_required"]
        assert gate_context(state, "round_acceptance")["pending_answer"]["client_request_id"] == "next-round"
        return

    assert connection_start_action(state) == "resume"
    wf, _ = _workflow(monkeypatch, state)
    entered = []
    async def gate(gs):
        entered.append(gs["analysis_state"].current_round)
        return gs

    _compile(wf, gate, "wait_for_user_input", "after_wait", [])
    await wf.resume(state.id, state)
    assert entered == [3]
