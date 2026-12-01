"""Unavailable visual review is truthful, durable, and non-blocking."""


import pytest

from backend.models.schemas import TaskStatus
from backend.services.report.artifacts import (
    eligible_artifacts,
    is_report_eligible,
)
from backend.tests.test_figure_revision_gate import BLOCKING, CLEAN, _run


def _review(**overrides):
    review = {
        "approved": False,
        "quality_score": 9,
        "review_unavailable": False,
        "feedback": "The labels are unreadable.",
        "suggestions": ["Increase the label size."],
        "must_fix": [],
        "requires_reanalysis": False,
    }
    review.update(overrides)
    return review


def _last_verdict_event(agent):
    events = [
        payload for kind, payload in agent.notifications
        if kind in ("figure_approved", "figure_revision")
        and isinstance(payload, dict)
    ]
    assert events
    return events[-1]


@pytest.mark.asyncio
async def test_explicit_rejection_is_not_overridden_by_a_high_score(tmp_path):
    agent, state, _ = await _run(
        tmp_path, [CLEAN] * 6, [_review(quality_score=10)] * 6
    )

    figure = state.publication_figures[0]
    assert figure.review_status.value == "revision_requested"
    assert is_report_eligible(figure) is False
    assert eligible_artifacts(state.publication_figures, state=state) == []

    event = _last_verdict_event(agent)
    assert event["approved"] is False
    assert event["figure"]["review_status"] == "revision_requested"
    assert "unreadable" in event["feedback"]


@pytest.mark.asyncio
async def test_approval_cannot_bypass_must_fix(tmp_path):
    agent, state, _ = await _run(
        tmp_path,
        [CLEAN] * 6,
        [_review(
            approved=True,
            must_fix=["Remove the overlapping legend."],
        )] * 6,
    )

    figure = state.publication_figures[0]
    assert figure.review_status.value == "revision_requested"
    assert is_report_eligible(figure) is False
    assert eligible_artifacts(state.publication_figures, state=state) == []

    event = _last_verdict_event(agent)
    assert event["approved"] is False
    assert "Remove the overlapping legend." in event["must_fix"]
    assert event["figure"]["review_status"] == "revision_requested"


@pytest.mark.asyncio
async def test_approval_cannot_bypass_requires_reanalysis(tmp_path):
    agent, state, _ = await _run(
        tmp_path,
        [CLEAN] * 6,
        [_review(
            approved=True,
            requires_reanalysis=True,
            feedback="The underlying comparison is not valid.",
        )] * 6,
    )

    figure = state.publication_figures[0]
    assert figure.review_status.value == "revision_requested"
    assert is_report_eligible(figure) is False
    assert "REQUIRES REANALYSIS" in (figure.pi_feedback or "")

    event = _last_verdict_event(agent)
    assert event["approved"] is False
    assert event["figure"]["review_status"] == "revision_requested"


@pytest.mark.asyncio
async def test_approval_cannot_bypass_a_measured_layout_defect(tmp_path):
    agent, state, _ = await _run(
        tmp_path,
        [BLOCKING] * 6,
        [_review(approved=True)] * 6,
    )

    figure = state.publication_figures[0]
    assert figure.review_status.value == "revision_requested"
    assert is_report_eligible(figure) is False
    assert eligible_artifacts(state.publication_figures, state=state) == []

    event = _last_verdict_event(agent)
    assert event["approved"] is False
    assert event["must_fix"]
    assert event["figure"]["layout_blocking"] is True


@pytest.mark.asyncio
async def test_clean_approval_is_the_same_verdict_in_record_event_and_report(tmp_path):
    agent, state, _ = await _run(
        tmp_path, [CLEAN], [_review(approved=True, must_fix=[])]
    )

    figure = state.publication_figures[0]
    assert figure.review_status.value == "approved"
    assert is_report_eligible(figure) is True
    assert eligible_artifacts(state.publication_figures, state=state) == [figure]

    event = _last_verdict_event(agent)
    assert event["approved"] is True
    assert event["figure"]["review_status"] == "approved"
    assert event["figure"]["id"] == figure.id


@pytest.mark.asyncio
async def test_unavailable_review_finalizes_without_revision_or_task(tmp_path):
    review = {
        "approved": False,
        "quality_score": None,
        "review_unavailable": True,
        "feedback": "vision provider unavailable",
        "suggestions": [],
        "must_fix": ["opinion must not become a gate"],
    }
    agent, state, result = await _run(tmp_path, [CLEAN], [review])

    figure = state.publication_figures[0]
    assert figure.review_status.value == "pending"
    assert figure.review_unavailable is True
    assert figure.producer_status == "published"
    assert figure.revision_count == 0
    assert figure.unresolved_must_fix == []
    assert figure.revision_history == [{
        "round": 1,
        "candidate_id": f"{figure.id}:review:1",
        "feedback": "vision provider unavailable",
        "suggestions": [],
        "must_fix": [],
        "quality_score": None,
        "review_unavailable": True,
    }]
    assert state.figure_revision_tasks == []
    assert state.status == TaskStatus.PENDING
    assert agent.revision_calls == []
    assert "Visual review was unavailable" in result
    event = next(
        payload for kind, payload in agent.notifications
        if kind == "figure_review" and isinstance(payload, dict)
    )
    assert event["approved"] is False
    assert event["quality_score"] is None
    assert event["review_unavailable"] is True
    # No verdict existed, so reviewer opinions cannot become must-fix items
    # on the authoritative event either.
    assert event["must_fix"] == []
    assert event["suggestions"] == []
    assert event["figure"]["review_unavailable"] is True
    assert is_report_eligible(figure) is True
    api_figure = state.to_api_dict()["publication_figures"][0]
    assert api_figure["review_status"] == "pending"
    assert api_figure["review_unavailable"] is True


@pytest.mark.asyncio
async def test_unavailable_review_does_not_waive_blocking_layout_defect(tmp_path):
    agent, state, _ = await _run(tmp_path, [BLOCKING], [{
        "approved": False,
        "quality_score": None,
        "review_unavailable": True,
        "feedback": "vision provider unavailable",
        "suggestions": [],
        "must_fix": [],
    }])

    figure = state.publication_figures[0]
    assert agent.revision_calls == []
    assert state.figure_revision_tasks == []
    assert is_report_eligible(figure) is False
