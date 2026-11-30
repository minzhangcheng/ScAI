"""B1 regression: proposal adoption, rewrite audit, and review evidence."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schema_parts.gate_decisions import (
    EscalationOption,
    EscalationQuestion,
)
from backend.models.schema_parts.ledger import Claim, LiteratureReference
from backend.models.schema_parts.round_loop import BatchReview, PendingBatchReview
from backend.models.schemas import ScoreDefinition
from backend.services.claim_ledger import apply_review_claims
from backend.services.escalations import build_batch_review_escalation
from backend.workflow.agent_nodes import text_plan_batch as batch
from backend.tests.test_phase2_review_fixes import _batch_pending, _review_state


CLAIM = {
    "claim_key": "c1",
    "text": "QC retained every cell in the batch.",
    "status": "supported",
    "core": False,
}

CLAIM_2 = {
    "claim_key": "c2",
    "text": "The retained cells support the aggregate trend.",
    "status": "supported",
    "core": False,
}

RELATION = {"from_claim": "c1", "to_claim": "c2", "relation": "depends_on"}


@pytest.fixture
def owner(monkeypatch):
    monkeypatch.setattr(
        batch, "persist_review_state", AsyncMock(return_value=True),
    )
    monkeypatch.setattr(
        batch, "_check_review_owner", AsyncMock(return_value=None),
    )
    return SimpleNamespace(
        pi_agent=SimpleNamespace(model="test"), session_id="s",
    )


def _question(*, continuation="stage2_planning", requested="redraw the figure"):
    return EscalationQuestion(
        text="Choose how to proceed.",
        options=[
            EscalationOption(
                label="Close",
                action={
                    "control_action": "close_review",
                    "continuation": continuation,
                },
            ),
            EscalationOption(
                label="Change",
                action={
                    "control_action": "request_changes",
                    "requested_change": requested,
                },
            ),
        ],
    )


def _proposal(**overrides):
    proposal = {
        "control_action": "close_review",
        "continuation": "stage2_planning",
        "reasoning": "The batch is complete.",
        "requested_change": "",
        "proposed_claims": [dict(CLAIM)],
        "claim_relations": [],
    }
    proposal.update(overrides)
    return proposal


async def _ask_and_answer(
    owner, state, pending, question, action, monkeypatch,
    *, hard_trigger=None, validation_stage=None,
):
    async def answer_now(owner_, state_, row, pending_=None):
        row.status = "answered"
        row.answered_by = "user"
        row.answer = dict(action)

    monkeypatch.setattr(batch, "_wait_for_batch_answer", answer_now)
    await batch.ask_batch_review_question(
        owner,
        state,
        pending,
        question=question,
        mandate=pending.mandate_snapshot,
        hard_trigger=hard_trigger,
        proposed_category="judgement",
        row_extra=(
            {"validation_stage": validation_stage}
            if validation_stage else None
        ),
    )
    return state.escalations[-1]


async def _finalize(owner, state, pending, dispatch):
    pending.validated_stages = ["model", "budget", "design", "readiness"]
    return await batch._resume_saved_batch_question(
        owner,
        state,
        pending,
        None,
        plan=state.current_plan,
        dispatch=dispatch,
        result={},
        graph_state={},
    )


def _manual_row(state, pending, options, answer):
    row = build_batch_review_escalation(
        state,
        dispatch_id=pending.dispatch_id,
        review_id=pending.review_id,
        batch_id=pending.batch_id,
        question=EscalationQuestion(text="Choose.", options=options),
        mandate=pending.mandate_snapshot,
        round_number=pending.round_number,
        stage=state.current_plan.stage,
    )
    row.status = "answered"
    row.answered_by = "user"
    row.answer = dict(answer)
    row.resolution_phase = "received"
    state.escalations.append(row)
    return row


def test_digest_covers_the_whole_guidance_body():
    def digest(control, continuation, body):
        return batch.proposal_digest_from_action({
            "control_action": control, "continuation": continuation, "requested_change": body,
        }, stage="stage1")

    assert digest("request_changes", "", " redraw ") == digest("request_changes", "", "redraw")
    assert digest("request_changes", "", "first\n  second") != digest("request_changes", "", "first second")
    prefix = "x" * 4000
    assert digest("request_changes", "", prefix + "a") != digest("request_changes", "", prefix + "b")
    assert digest("stop", "", "") == digest("close_review", "end_analysis", "")
    assert digest("close_review", "continue_workflow", "") == digest("close_review", "stage2_planning", "")


@pytest.mark.asyncio
async def test_matching_option_books_the_proposal(owner, monkeypatch):
    state = _review_state()
    pending, dispatch = _batch_pending(state)
    batch._stored_review_proposal(
        state,
        pending,
        _proposal(
            control_action="request_changes",
            continuation="",
            requested_change="redraw the figure",
        ),
    )
    question = _question(requested="redraw the figure")
    row = await _ask_and_answer(
        owner,
        state,
        pending,
        question,
        question.options[1].action,
        monkeypatch,
    )
    # The published map is index-addressed, revision-bound and on the row.
    entries = row.result_summary["option_proposal_map"]
    assert set(entries) == {"0", "1"}
    assert entries["1"]["revision"] == pending.proposal_revision
    assert entries["1"]["option_index"] == 1

    await batch._commit_received_batch_answer(owner, state, pending, row)
    assert pending.accepted_proposal_revision == pending.proposal_revision
    assert pending.proposed_claims == [CLAIM]

    await _finalize(owner, state, pending, dispatch)
    assert [claim.text for claim in state.claims] == [CLAIM["text"]]
    final = state.batch_reviews[-1]
    assert final.origin == "user"
    assert final.claim_ids == [state.claims[0].id]
    assert final.proposal_revision == 0


@pytest.mark.asyncio
async def test_rejecting_the_close_and_redoing_never_books_its_claims(
    owner, monkeypatch,
):
    state = _review_state()
    pending, dispatch = _batch_pending(state)
    batch._stored_review_proposal(state, pending, _proposal())

    row = await _ask_and_answer(
        owner,
        state,
        pending,
        _question(),
        {
            "control_action": "request_changes",
            "requested_change": "recheck the grouping",
        },
        monkeypatch,
    )
    await batch._commit_received_batch_answer(owner, state, pending, row)

    assert pending.proposed_claims == []
    assert pending.claim_relations == []
    assert pending.rewritten_proposal_revision == pending.proposal_revision
    assert pending.accepted_proposal_revision == -1
    rewrite = state.batch_reviews[-1]
    assert rewrite.origin == "proposal_rewrite"
    assert rewrite.proposal_revision == 1
    assert rewrite.control_action == "close_review"
    assert rewrite.requested_changes is None
    assert rewrite.proposed_claims == [CLAIM]
    assert rewrite.actor == "user"
    assert rewrite.rewrite_reason
    assert ":r1:rewrite" in rewrite.id

    result = await _finalize(owner, state, pending, dispatch)
    assert result["control_action"] == "request_changes"
    assert state.claims == []
    final = state.batch_reviews[-1]
    assert final.origin != "proposal_rewrite"
    assert final.claim_ids == []
    assert final.proposed_claims == []
    assert final.ledger_warnings == ["proposal_rewritten"]


@pytest.mark.asyncio
async def test_same_action_with_a_different_change_is_a_rewrite(
    owner, monkeypatch,
):
    state = _review_state()
    pending, dispatch = _batch_pending(state)
    batch._stored_review_proposal(
        state,
        pending,
        _proposal(
            control_action="request_changes",
            continuation="",
            requested_change="redraw the figure",
        ),
    )
    row = await _ask_and_answer(
        owner,
        state,
        pending,
        _question(requested="redraw the figure"),
        {
            "control_action": "request_changes",
            "requested_change": "recheck the grouping",
        },
        monkeypatch,
    )
    await batch._commit_received_batch_answer(owner, state, pending, row)

    rewrite = state.batch_reviews[-1]
    assert rewrite.origin == "proposal_rewrite"
    assert rewrite.control_action == "request_changes"
    assert rewrite.requested_changes == "redraw the figure"
    assert [item["text"] for item in rewrite.proposed_claims] == [CLAIM["text"]]
    assert pending.proposed_claims == []

    await _finalize(owner, state, pending, dispatch)
    assert state.claims == []


@pytest.mark.asyncio
async def test_rewrite_audit_is_idempotent_and_survives_pending_clear(
    owner, monkeypatch,
):
    state = _review_state()
    pending, _dispatch = _batch_pending(state)
    batch._stored_review_proposal(state, pending, _proposal())
    row = await _ask_and_answer(
        owner,
        state,
        pending,
        _question(),
        {
            "control_action": "request_changes",
            "requested_change": "recheck the grouping",
        },
        monkeypatch,
    )
    await batch._commit_received_batch_answer(owner, state, pending, row)
    archive = state.batch_reviews[-1]
    count = len(state.batch_reviews)

    # A retry of the same revision cannot duplicate the audit record, and a
    # new revision gets its own identity.
    batch.append_batch_review(
        state,
        pending=pending,
        review={
            "control_action": "close_review",
            "continuation": "stage2_planning",
            "requested_change": "",
            "origin": batch.PROPOSAL_REWRITE_ORIGIN,
        },
        actor="user",
        control_action="close_review",
        suffix="rewrite",
        proposal_revision=1,
        rewrite_reason="retry",
        proposed_claims=[dict(CLAIM)],
        claim_relations=[],
    )
    assert len(state.batch_reviews) == count
    batch.append_batch_review(
        state,
        pending=pending,
        review={
            "control_action": "close_review",
            "continuation": "stage2_planning",
            "requested_change": "",
            "origin": batch.PROPOSAL_REWRITE_ORIGIN,
        },
        actor="user",
        control_action="close_review",
        suffix="rewrite",
        proposal_revision=2,
        rewrite_reason="second revision",
        proposed_claims=[dict(CLAIM)],
        claim_relations=[],
    )
    assert len(state.batch_reviews) == count + 1

    state.round_loop.pending_execution_review = None
    reloaded = type(state).model_validate_json(state.model_dump_json())
    preserved = next(item for item in reloaded.batch_reviews if item.id == archive.id)
    assert preserved.origin == "proposal_rewrite"
    assert preserved.proposed_claims == [CLAIM]
    assert preserved.proposal_revision == 1


@pytest.mark.asyncio
async def test_direct_co_pi_proposal_still_books_and_replay_returns_ids(
    owner, monkeypatch,
):
    state = _review_state()
    pending, dispatch = _batch_pending(state)
    batch._stored_review_proposal(state, pending, _proposal())

    result = await _finalize(owner, state, pending, dispatch)
    assert result["control_action"] == "close_review"
    assert pending.accepted_proposal_revision == pending.proposal_revision
    assert len(state.claims) == 1
    final_action_id = state.batch_reviews[-1].id

    first = apply_review_claims(
        state, pending, pending.review, review_action_id=final_action_id,
    )
    second = apply_review_claims(
        state, pending, pending.review, review_action_id=final_action_id,
    )
    assert first.claim_ids == second.claim_ids == [state.claims[0].id]
    assert len(state.claims) == 1

    state.round_loop.pending_execution_review = None
    reloaded = type(state).model_validate_json(state.model_dump_json())
    assert [claim.text for claim in reloaded.claims] == [CLAIM["text"]]
    assert reloaded.batch_reviews[-1].claim_ids == first.claim_ids


def _legacy_pending(state, dispatch):
    pending = PendingBatchReview.model_validate({
        "batch_id": dispatch.dispatch_id,
        "dispatch_id": dispatch.dispatch_id,
        "round_number": state.current_round,
        "budget_scope": dispatch.budget_scope,
        "plan_id": state.current_plan.id,
        "review_id": "review-legacy",
        "proposal_revision": 1,
        "review": {
            "control_action": "close_review",
            "continuation": "stage2_planning",
            "reasoning": "Legacy close proposal.",
        },
        "proposed_claims": [dict(CLAIM)],
        "claim_relations": [],
    })
    # 0.65.92 rows have no adoption/summary fields at all.
    assert pending.proposal_summary == {}
    assert pending.accepted_proposal_revision == -1
    assert pending.rewritten_proposal_revision == -1
    state.round_loop.pending_execution_review = pending
    return pending


@pytest.mark.asyncio
async def test_06592_unequivocal_answer_still_books(owner):
    state = _review_state()
    _, dispatch = _batch_pending(state)
    pending = _legacy_pending(state, dispatch)
    row = _manual_row(
        state,
        pending,
        [
            EscalationOption(
                label="Close",
                action={
                    "control_action": "close_review",
                    "continuation": "stage2_planning",
                },
            ),
            EscalationOption(
                label="Change",
                action={
                    "control_action": "request_changes",
                    "requested_change": "redo",
                },
            ),
        ],
        {
            "control_action": "close_review",
            "continuation": "stage2_planning",
        },
    )
    await batch._commit_received_batch_answer(owner, state, pending, row)
    assert pending.accepted_proposal_revision == 1
    assert pending.proposed_claims == [CLAIM]
    assert state.batch_reviews == []


@pytest.mark.asyncio
async def test_06592_ambiguous_answer_is_audit_only_without_error(owner):
    state = _review_state()
    _, dispatch = _batch_pending(state)
    pending = _legacy_pending(state, dispatch)
    row = _manual_row(
        state,
        pending,
        [
            EscalationOption(
                label="Close A",
                action={
                    "control_action": "close_review",
                    "continuation": "stage2_planning",
                },
            ),
            EscalationOption(
                label="Close B",
                action={
                    "control_action": "close_review",
                    "continuation": "stage2_planning",
                },
            ),
        ],
        {
            "control_action": "close_review",
            "continuation": "stage2_planning",
        },
    )
    await batch._commit_received_batch_answer(owner, state, pending, row)
    assert pending.accepted_proposal_revision == -1
    assert pending.rewritten_proposal_revision == 1
    assert pending.proposed_claims == []
    rewrite = state.batch_reviews[-1]
    assert rewrite.origin == "proposal_rewrite"
    assert rewrite.proposed_claims == [CLAIM]
    assert rewrite.proposal_revision == 1


@pytest.mark.asyncio
async def test_06592_overwritten_consumed_answer_is_preserved_as_audit(owner):
    state = _review_state()
    _, dispatch = _batch_pending(state)
    pending = _legacy_pending(state, dispatch)
    pending.review = {
        "control_action": "close_review",
        "continuation": "stage2_planning",
        "reasoning": "The user's stored answer.",
    }
    pending.validation_actor = "user"
    pending.validated_stages = ["model", "budget", "design", "readiness"]
    row = _manual_row(
        state,
        pending,
        [
            EscalationOption(
                label="Close",
                action={
                    "control_action": "close_review",
                    "continuation": "stage2_planning",
                },
            ),
        ],
        {
            "control_action": "close_review",
            "continuation": "stage2_planning",
        },
    )
    row.resolution_phase = "consumed"
    await batch._resume_saved_batch_question(
        owner,
        state,
        pending,
        row,
        plan=state.current_plan,
        dispatch=dispatch,
        result={},
        graph_state={},
    )
    assert state.claims == []
    rewrite = next(
        item for item in state.batch_reviews
        if item.origin == "proposal_rewrite"
    )
    assert rewrite.proposed_claims == [CLAIM]
    assert rewrite.review_diagnostics.get("original_proposal_unavailable") is True


def test_rewrite_audit_is_attached_from_records_and_never_a_review_action():
    from backend.services.batch_dossier import _rewritten_proposal_projection
    from backend.services.review_history import iter_review_history

    state = _review_state()
    state.batch_reviews = [BatchReview(
        id="review-1:close_review:r1:rewrite",
        review_attempt_id="dispatch-1",
        dispatch_id="dispatch-1",
        round_number=1,
        budget_scope="r1:stage1",
        plan_id="plan-1",
        plan_version="plan-1",
        actor="user",
        control_action="close_review",
        origin=batch.PROPOSAL_REWRITE_ORIGIN,
        proposal_revision=1,
        rewrite_reason="The received answer replaced the proposal.",
        proposed_claims=[dict(CLAIM)],
        lineage_id="main",
    )]
    projected = _rewritten_proposal_projection(state)
    assert projected[0]["proposed_claims"] == [CLAIM]
    assert projected[0]["proposal_revision"] == 1
    assert projected[0]["rewrite_reason"]
    # Operational readers never count it as an approval/retry/closure.
    assert iter_review_history(state) == []


def test_inspection_resolves_claims_scores_and_references():
    from backend.agents.pi.execution_review_batch import (
        collect_inspection_evidence,
    )

    state = _review_state()
    claim = Claim(
        id="claim-live", text="Live claim.", scope="annotation",
        status="supported", created_round=1, lineage_id="main",
        source_kind="synthesis", source_id="s",
    )
    score = ScoreDefinition(
        id="score-live", score_name="response", method="score_genes",
        description="panel", lineage_id="main", round_number=1,
    )
    reference = LiteratureReference(
        id="ref-live", source_kind="consultation", source_id="c",
        pmid="12345", title="Stored paper", lineage_id="main",
    )
    state.claims = [claim]
    state.score_definitions = [score]
    state.literature_references = [reference]
    batch_payload = {
        "claims": [{
            "id": "claim-1", "text": "Projected claim.", "scope": "annotation",
            "status": "supported", "core": True, "lifecycle": "active",
            "evidence_kinds": ["finding"],
        }],
        "score_definitions": [{
            "score_id": "score-1", "score_name": "s", "method": "m",
            "execution_id": "e1", "execution_binding_status": "bound",
            "is_current": True, "round_number": 1,
        }],
        "literature_references": [{
            "reference_id": "ref-1", "pmid": "999", "title": "Projected",
            "year": "2024", "source_kind": "consultation", "source_id": "c",
        }],
    }
    evidence = collect_inspection_evidence(
        state,
        batch_payload,
        ["claim-1", "score-1", "ref-1", "claim-live", "score-live", "ref-live"],
    )
    by_id = {item["id"]: item for item in evidence}
    assert by_id["claim-1"]["kind"] == "claim"
    assert by_id["score-1"]["kind"] == "score"
    assert by_id["ref-1"]["kind"] == "literature_reference"
    assert by_id["claim-live"]["kind"] == "claim"
    assert by_id["score-live"]["kind"] == "score"
    assert by_id["ref-live"]["kind"] == "literature_reference"
    assert all(item["kind"] != "not_found" for item in evidence)


def test_review_payload_includes_new_sections_and_caps_the_package():
    from backend.agents.pi.execution_review_batch import (
        BATCH_DOSSIER_MAX_CHARS,
        build_batch_review_payload,
    )

    plan = SimpleNamespace(id="plan-1", stage="stage1")
    # Small package: every new section is carried through the whitelist.
    small = build_batch_review_payload(
        plan,
        {
            "claims": [{"id": "claim-1", "text": "c"}],
            "literature_references": [{"reference_id": "ref-1"}],
            "score_definitions": [{"score_id": "score-1"}],
            "rewritten_proposals": [{
                "id": "review-1:close_review:r1:rewrite",
                "proposed_claims": [dict(CLAIM)],
            }],
        },
        "",
        "completed",
    )
    assert small["claims"] == [{"id": "claim-1", "text": "c"}]
    assert small["literature_references"] == [{"reference_id": "ref-1"}]
    assert small["score_definitions"] == [{"score_id": "score-1"}]
    assert small["rewritten_proposals"][0]["id"].endswith(":rewrite")

    # Large package: the second trimming layer caps the actual serialized
    # payload and leaves removed ids inspectable through ``omitted``.
    batch_payload = {
        "plan_document": "p" * 24_000,
        "summary": "s" * 6_000,
        "claims": [
            {"id": f"claim-{i}", "text": "x" * 4_000}
            for i in range(10)
        ],
        "literature_references": [
            {"reference_id": f"ref-{i}", "title": "y" * 1_000}
            for i in range(5)
        ],
        "score_definitions": [
            {"score_id": f"score-{i}", "score_name": "z" * 500}
            for i in range(5)
        ],
    }
    payload = build_batch_review_payload(
        plan, batch_payload, "", "completed",
    )
    assert payload["claims"]
    assert payload["literature_references"]
    assert payload["score_definitions"]
    assert len(json.dumps(payload, ensure_ascii=False, default=str)) <= (
        BATCH_DOSSIER_MAX_CHARS
    )
    assert payload["omitted"]["claim"]


def test_dossier_trimming_and_score_lineage_filter():
    from backend.services.batch_dossier import _fit_dossier, _score_projection

    state = _review_state()
    main_score = ScoreDefinition(
        id="score-main", score_name="a", method="m", description="d",
        lineage_id="main", round_number=1,
    )
    sibling_score = ScoreDefinition(
        id="score-other", score_name="b", method="m", description="d",
        lineage_id="other", round_number=1,
    )
    state.score_definitions = [main_score, sibling_score]
    assert [item["score_id"] for item in _score_projection(state)] == [
        main_score.id,
    ]

    payload = {
        "plan_document": "p" * 1_000,
        "claims": [
            {"id": "claim-1", "text": "x" * 500},
        ],
        "score_definitions": [
            {"score_id": f"score-{i}", "score_name": "z" * 2_000}
            for i in range(20)
        ],
    }
    fitted = _fit_dossier(payload, 10_000)
    assert len(json.dumps(fitted, ensure_ascii=False, default=str)) <= 10_000
    assert fitted["omitted"]["claim"]
    assert fitted["omitted"]["score"]


def test_custom_answer_cannot_grant_or_change_outcome_by_matching_fields():
    stage = "stage1"
    proposal = {
        "control_action": "close_review",
        "continuation": "stage2_planning",
        "requested_change": "",
    }
    digest = batch.proposal_digest_from_action(proposal, stage=stage)
    for extra in (
        {"extension_cycles": 2},
        {"accept_design": True},
        {"round_status": "needs_more_work"},
    ):
        assert batch.proposal_digest_from_action(
            {**proposal, **extra}, stage=stage,
        ) != digest
    # Empty defaults and regenerated/transport fields do not change identity.
    assert batch.proposal_digest_from_action(
        {
            **proposal,
            "extension_cycles": None,
            "accept_design": False,
            "reasoning": "regenerated",
        },
        stage=stage,
    ) == digest


@pytest.mark.asyncio
async def test_duplicate_published_options_never_adopt_silently(owner):
    state = _review_state()
    pending, _dispatch = _batch_pending(state)
    batch._stored_review_proposal(state, pending, _proposal())
    revision = pending.proposal_revision
    entry = batch._summary_from_action(
        _proposal(), stage=state.current_plan.stage, revision=revision,
    )
    entry["option_index"] = 0
    row = _manual_row(
        state,
        pending,
        [
            EscalationOption(
                label="Close",
                action={
                    "control_action": "close_review",
                    "continuation": "stage2_planning",
                },
            ),
        ],
        {
            "control_action": "close_review",
            "continuation": "stage2_planning",
        },
    )
    summary = dict(row.result_summary or {})
    summary.update({
        "proposal_revision": revision,
        "option_proposal_map": {
            "0": entry,
            "1": {**entry, "option_index": 1},
        },
    })
    row.result_summary = summary
    await batch._commit_received_batch_answer(owner, state, pending, row)
    assert pending.accepted_proposal_revision == -1
    assert pending.rewritten_proposal_revision == revision
    assert state.batch_reviews[-1].origin == "proposal_rewrite"


@pytest.mark.asyncio
async def test_later_human_override_at_same_revision_cancels_acceptance(
    owner,
):
    state = _review_state()
    pending, _dispatch = _batch_pending(state)
    batch._stored_review_proposal(state, pending, _proposal())
    revision = pending.proposal_revision
    pending.accepted_proposal_revision = revision
    pending.review = {
        "control_action": "close_review",
        "continuation": "stage2_planning",
    }
    row = _manual_row(
        state,
        pending,
        _question().options,
        {
            "control_action": "request_changes",
            "requested_change": "recheck the grouping",
        },
    )
    await batch._commit_received_batch_answer(owner, state, pending, row)
    assert pending.accepted_proposal_revision == -1
    assert pending.rewritten_proposal_revision == revision
    assert pending.proposed_claims == []
    assert state.batch_reviews[-1].origin == "proposal_rewrite"


def _row_with_published_map(state, pending, options, answer):
    row = _manual_row(state, pending, options, answer)
    revision = int(pending.proposal_revision or 0)
    row.result_summary = {
        **(row.result_summary or {}),
        "proposal_revision": revision,
        "option_proposal_map": {
            str(index): {
                **batch._summary_from_action(
                    option.action, stage=state.current_plan.stage,
                    revision=revision,
                ),
                "option_index": index,
            }
            for index, option in enumerate(options)
        },
    }
    return row


@pytest.mark.asyncio
async def test_published_design_consent_adopts_and_keeps_relations(
    owner, monkeypatch,
):
    state = _review_state()
    pending, dispatch = _batch_pending(state)
    proposal = _proposal(
        remaining_limitations=["Some labels remain provisional."],
        proposed_claims=[dict(CLAIM), dict(CLAIM_2)],
        claim_relations=[dict(RELATION)],
    )
    batch._stored_review_proposal(state, pending, proposal)
    revision = pending.proposal_revision
    question = batch._design_escalation_question(
        {"policy_changes": [
            {"path": "cohort.min_cells", "before": 50, "after": 30},
        ]},
        proposal,
    )
    consent = question.options[0].action
    assert consent["accept_design"] is True

    row = await _ask_and_answer(
        owner, state, pending, question, consent, monkeypatch,
        hard_trigger="design_change_observed", validation_stage="design",
    )
    # The answer is first proven to be exactly this published option under
    # the displayed revision; the consent grant is part of that full digest.
    assert row.result_summary["option_proposal_map"]["0"]["digest"] == (
        batch.proposal_digest_from_action(
            question.options[0].action, stage=state.current_plan.stage,
        )
    )
    await batch._commit_received_batch_answer(owner, state, pending, row)

    assert pending.accepted_proposal_revision == revision
    assert pending.rewritten_proposal_revision == -1
    assert pending.proposed_claims == [CLAIM, CLAIM_2]
    assert pending.claim_relations == [RELATION]
    assert not any(
        item.origin == batch.PROPOSAL_REWRITE_ORIGIN
        for item in state.batch_reviews
    )

    # Replaying the same consent receipt adopts the same revision again and
    # archives no second rewrite.
    reviews_before = len(state.batch_reviews)
    assert batch._adjudicate_received_proposal(
        state, pending, row, dict(row.answer),
    ) is True
    assert pending.accepted_proposal_revision == revision
    assert len(state.batch_reviews) == reviews_before

    result = await _finalize(owner, state, pending, dispatch)
    assert result["control_action"] == "close_review"
    assert len(state.claims) == 2
    final = state.batch_reviews[-1]
    assert final.claim_ids == [claim.id for claim in state.claims]
    assert final.ledger_warnings == []
    assert [
        (item.from_claim, item.to_claim, item.relation)
        for item in state.claim_relations
    ] == [(state.claims[0].id, state.claims[1].id, "depends_on")]


@pytest.mark.asyncio
async def test_06592_design_consent_option_adopts_from_the_proposal_body(owner):
    state = _review_state()
    _, dispatch = _batch_pending(state)
    pending = _legacy_pending(state, dispatch)
    question = batch._design_escalation_question({}, _proposal())
    consent = question.options[0].action
    row = _row_with_published_map(state, pending, question.options, consent)
    # An old row has no proposal summary; its still-present proposal body is
    # sufficient evidence once the answer is bound to one published option.
    assert batch._received_answer_adopts_proposal(
        state, pending, row, consent,
    ) is True
    assert batch._adjudicate_received_proposal(
        state, pending, row, consent,
    ) is True
    assert pending.accepted_proposal_revision == 1
    assert pending.proposed_claims == [CLAIM]
    assert state.batch_reviews == []


@pytest.mark.asyncio
async def test_published_budget_grant_adopts_without_changing_guidance(
    owner, monkeypatch,
):
    state = _review_state()
    pending, dispatch = _batch_pending(state)
    proposal = _proposal(
        control_action="request_changes",
        continuation="",
        requested_change="redraw the figure",
        proposed_claims=[dict(CLAIM), dict(CLAIM_2)],
        claim_relations=[dict(RELATION)],
    )
    batch._stored_review_proposal(state, pending, proposal)
    revision = pending.proposal_revision
    question = batch._budget_escalation_question(
        proposal,
        scope=pending.budget_scope,
        issues=[{
            "limit_kind": "cycles",
            "code": "execution_cycle_budget_exhausted",
            "remaining": 0,
        }],
    )
    granted = question.options[0].action
    assert granted["extension_cycles"] == 1
    assert granted["requested_change"] == "redraw the figure"

    row = await _ask_and_answer(
        owner, state, pending, question, granted, monkeypatch,
        hard_trigger="execution_cycle_budget_exhausted",
        validation_stage="budget",
    )
    await batch._commit_received_batch_answer(owner, state, pending, row)

    assert pending.accepted_proposal_revision == revision
    assert pending.rewritten_proposal_revision == -1
    assert pending.proposed_claims == [CLAIM, CLAIM_2]
    assert pending.claim_relations == [RELATION]
    assert any(
        extension.extra_cycles == 1
        for extension in state.round_loop.budget_extensions
    )

    result = await _finalize(owner, state, pending, dispatch)
    assert result["control_action"] == "request_changes"
    assert len(state.claims) == 2
    final = state.batch_reviews[-1]
    assert final.claim_ids == [claim.id for claim in state.claims]
    assert final.ledger_warnings == []
    assert len(state.claim_relations) == 1


@pytest.mark.asyncio
async def test_unpublished_consent_grant_is_never_adoption(owner):
    state = _review_state()
    pending, _dispatch = _batch_pending(state)
    batch._stored_review_proposal(
        state, pending,
        _proposal(
            proposed_claims=[dict(CLAIM)],
            claim_relations=[dict(RELATION)],
        ),
    )
    revision = pending.proposal_revision
    plain = {
        "control_action": "close_review",
        "continuation": "stage2_planning",
    }
    answer = {**plain, "accept_design": True}
    row = _row_with_published_map(
        state, pending,
        [EscalationOption(label="Close", action=dict(plain))],
        answer,
    )
    # The answer adds authority that no published option carries: it fails
    # the complete published-option match before adoption is even considered.
    assert batch._published_option_for_answer(
        state, pending, row, answer,
    ) is None
    assert batch._adjudicate_received_proposal(
        state, pending, row, answer,
    ) is True
    assert pending.accepted_proposal_revision == -1
    assert pending.rewritten_proposal_revision == revision
    assert pending.proposed_claims == []
    assert pending.claim_relations == []
    rewrite = state.batch_reviews[-1]
    assert rewrite.origin == batch.PROPOSAL_REWRITE_ORIGIN
    assert rewrite.proposed_claims == [CLAIM]
    assert rewrite.claim_relations == [RELATION]


@pytest.mark.asyncio
@pytest.mark.parametrize("selected_grant", [None, 2])
async def test_removing_or_replacing_a_proposed_grant_is_a_rewrite(
    owner, selected_grant,
):
    state = _review_state()
    pending, _dispatch = _batch_pending(state)
    batch._stored_review_proposal(
        state, pending,
        _proposal(
            control_action="request_changes",
            continuation="",
            requested_change="redraw the figure",
            extension_cycles=1,
            proposed_claims=[dict(CLAIM)],
            claim_relations=[dict(RELATION)],
        ),
    )
    revision = pending.proposal_revision
    option = {
        "control_action": "request_changes",
        "requested_change": "redraw the figure",
    }
    if selected_grant is not None:
        option["extension_cycles"] = selected_grant
    row = _row_with_published_map(
        state, pending,
        [EscalationOption(label="Change", action=option)],
        dict(option),
    )
    # The receipt is a real published option, so only the separate adoption
    # identity can reject the dropped/replaced grant.
    assert batch._published_option_for_answer(
        state, pending, row, dict(option),
    ) is not None
    assert batch._received_answer_adopts_proposal(
        state, pending, row, dict(option),
    ) is False
    assert batch._adjudicate_received_proposal(
        state, pending, row, dict(option),
    ) is True
    assert pending.accepted_proposal_revision == -1
    assert pending.rewritten_proposal_revision == revision
    rewrite = state.batch_reviews[-1]
    assert rewrite.origin == batch.PROPOSAL_REWRITE_ORIGIN
    assert rewrite.proposed_claims == [CLAIM]
    assert rewrite.claim_relations == [RELATION]


def test_adoption_identity_excludes_only_added_authority():
    stage = "stage1"
    close = {
        "control_action": "close_review",
        "continuation": "stage2_planning",
    }
    # Adding a published consent grant leaves the proposed decision intact.
    assert batch._matches_proposal_adoption(
        close, {**close, "accept_design": True}, stage=stage,
    ) is True
    # A grant the proposal itself carried must be retained byte-for-byte.
    revision = {
        "control_action": "request_changes",
        "requested_change": "redo",
        "extension_cycles": 1,
    }
    assert batch._matches_proposal_adoption(
        revision, dict(revision), stage=stage,
    ) is True
    assert batch._matches_proposal_adoption(
        revision,
        {"control_action": "request_changes", "requested_change": "redo"},
        stage=stage,
    ) is False
    assert batch._matches_proposal_adoption(
        revision, {**revision, "extension_cycles": 2}, stage=stage,
    ) is False
    # Limitations, guidance and continuation stay inside the identity.
    limited = {**close, "remaining_limitations": ["cohort: undeclared"]}
    assert batch._matches_proposal_adoption(
        limited, {**close, "accept_design": True}, stage=stage,
    ) is False
    assert batch._matches_proposal_adoption(
        close, {**close, "continuation": "end_analysis"}, stage=stage,
    ) is False


@pytest.mark.asyncio
async def test_answer_published_for_another_revision_never_adopts(owner):
    state = _review_state()
    pending, _dispatch = _batch_pending(state)
    batch._stored_review_proposal(state, pending, _proposal())
    question = _question()
    answer = question.options[0].action
    row = _row_with_published_map(state, pending, question.options, answer)
    pending.proposal_revision += 1

    assert batch._published_option_for_answer(
        state, pending, row, answer,
    ) is None
    assert batch._adjudicate_received_proposal(
        state, pending, row, answer,
    ) is True
    assert pending.accepted_proposal_revision == -1
    assert pending.rewritten_proposal_revision == pending.proposal_revision
    rewrite = state.batch_reviews[-1]
    assert rewrite.origin == batch.PROPOSAL_REWRITE_ORIGIN
    assert rewrite.proposed_claims == [CLAIM]


@pytest.mark.asyncio
async def test_consent_option_may_not_drop_proposed_limitations(owner):
    state = _review_state()
    pending, _dispatch = _batch_pending(state)
    proposal = _proposal(
        remaining_limitations=["cohort: undeclared min_cells"],
        proposed_claims=[dict(CLAIM)],
    )
    batch._stored_review_proposal(state, pending, proposal)
    revision = pending.proposal_revision
    question = batch._design_escalation_question({}, proposal)
    assert question.options[0].action["remaining_limitations"] == proposal["remaining_limitations"]
    # A historical question may have actually offered a different close.
    question.options[0].action.pop("remaining_limitations")
    consent = {**question.options[0].action, "accept_design": True}
    row = _row_with_published_map(state, pending, question.options, consent)
    assert batch._published_option_for_answer(
        state, pending, row, consent,
    ) is not None
    assert batch._received_answer_adopts_proposal(
        state, pending, row, consent,
    ) is False
    assert batch._adjudicate_received_proposal(
        state, pending, row, consent,
    ) is True
    assert pending.accepted_proposal_revision == -1
    assert pending.rewritten_proposal_revision == revision
    rewrite = state.batch_reviews[-1]
    assert rewrite.origin == batch.PROPOSAL_REWRITE_ORIGIN
    assert rewrite.remaining_limitations == ["cohort: undeclared min_cells"]
    assert rewrite.proposed_claims == [CLAIM]


@pytest.mark.parametrize("offer_both_amounts", [False, True])
def test_changed_extension_is_not_a_replay_of_an_accepted_receipt(offer_both_amounts):
    state = _review_state()
    pending, _ = _batch_pending(state)
    terms = {"control_action": "request_changes", "requested_change": "redraw the figure"}
    batch._stored_review_proposal(state, pending, _proposal(**terms, continuation=""))
    prior = {**terms, "extension_cycles": 1}
    different = {**terms, "extension_cycles": 2}
    options = [EscalationOption(label="Extend by one", action=prior)]
    if offer_both_amounts:
        options.append(EscalationOption(label="Extend by two", action=different))
    row = _manual_row(state, pending, options, prior)
    row.resolution_phase = "consumed"
    row.result_summary = {"answer": prior, "applied": True}
    pending.accepted_proposal_revision = pending.proposal_revision
    # The projection of an applied review does not itself carry the granted amount.
    pending.review = {**terms, "escalation_id": row.id}
    assert batch._adjudicate_received_proposal(state, pending, row, prior)
    assert pending.rewritten_proposal_revision == -1
    assert pending.proposed_claims
    assert batch._adjudicate_received_proposal(state, pending, row, different)
    assert pending.rewritten_proposal_revision == pending.proposal_revision
    assert not pending.proposed_claims
