"""Strict review verdicts at both figure-review entry points."""

import json
from types import SimpleNamespace

import pytest

from backend.agents.pi import figures as pi_figures
from backend.agents.pi.figure_text import parse_figure_review_response
from backend.models.schemas import AnalysisState, PublicationFigure
from backend.workflow import callbacks as callbacks_module
from backend.workflow.callbacks import CallbacksMixin


def _figure():
    return PublicationFigure(
        name="result",
        description="A result figure",
        figure_type="umap",
        png_path="/tmp/result.png",
        pdf_path="/tmp/result.pdf",
    )


class _ReviewAgent:
    """The minimal agent surface shared by the vision-review callback."""

    llm_client = SimpleNamespace()
    model = "test/model"

    def _set_llm_context(self):
        return None

    def _safe_parse_json(self, text, default=None):
        try:
            return json.loads(text)
        except Exception:
            return default or {}


class _CallbackHarness(CallbacksMixin):
    session_id = "figure-verdict-test"
    _figure_review_context = ""


class _PIHarness(pi_figures.FiguresMixin):
    session_id = "figure-verdict-pi"
    has_vision = True
    llm_client = SimpleNamespace(base_url="")
    model = "test/model"
    system_prompt = ""

    def _set_llm_context(self):
        return None

    def _safe_parse_json(self, text, default=None):
        try:
            return json.loads(text)
        except Exception:
            return default or {}


def _patch_vision(monkeypatch, module, payload):
    async def _fake(*args, **kwargs):
        return SimpleNamespace(content=json.dumps(payload))

    monkeypatch.setattr(module, "replay_safe_vision_call", _fake)
    monkeypatch.setattr(
        module, "responses_prefix_cache_plan", lambda *a, **k: None,
        raising=False,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload,expected_approved,expected_unavailable",
    [
        ({"approved": False, "quality_score": 8}, False, False),
        ({"approved": "false", "quality_score": 8}, False, False),
        ({"approved": " TRUE ", "quality_score": 8}, True, False),
        ({"approved": "yes", "quality_score": 8}, False, True),
        ({"quality_score": 8}, False, True),
        ({"approved": True, "requires_reanalysis": "false"}, True, False),
        ({"approved": True, "requires_reanalysis": "maybe"}, False, True),
    ],
)
async def test_backup_callback_uses_the_shared_strict_verdict(
    monkeypatch, payload, expected_approved, expected_unavailable
):
    _patch_vision(monkeypatch, callbacks_module, payload)

    review = await _CallbackHarness()._vision_figure_review(
        _ReviewAgent(), _figure(), "prompt", "image",
    )

    assert bool(review.get("review_unavailable", False)) is expected_unavailable
    assert review["approved"] is expected_approved
    if expected_unavailable:
        assert review["must_fix"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload,expected_approved,expected_unavailable",
    [
        ({"approved": False, "quality_score": 8}, False, False),
        ({"approved": "false", "quality_score": 8}, False, False),
        ({"approved": "true", "quality_score": 8}, True, False),
        ({"approved": 1, "quality_score": 8}, False, True),
        ({"quality_score": 8}, False, True),
        ({"approved": True, "requires_reanalysis": "false"}, True, False),
        ({"approved": True, "requires_reanalysis": "maybe"}, False, True),
    ],
)
async def test_pi_review_uses_the_shared_strict_verdict(
    monkeypatch, payload, expected_approved, expected_unavailable
):
    _patch_vision(monkeypatch, pi_figures, payload)
    state = AnalysisState(
        user_id="u", name="Project", initial_instruction="Inspect the result",
    )

    review = await _PIHarness().review_figure(state, _figure(), "image")

    assert bool(review.get("review_unavailable", False)) is expected_unavailable
    assert review["approved"] is expected_approved


class _SupervisorAgent:
    def _compress_base64_figure(self, value):
        return value


class _SoleSupervisorHarness(CallbacksMixin):
    session_id = "supervisor-only-test"
    _vision_settings = {"pi": False, "bioinformatics": False}
    supervisor_agent = _SupervisorAgent()


@pytest.mark.asyncio
async def test_supervisor_only_review_never_flips_an_explicit_rejection(monkeypatch):
    async def _review(*args, **kwargs):
        return {
            "approved": False,
            "quality_score": 8,
            "feedback": "Labels are still unreadable.",
            "suggestions": ["Increase label size."],
            "must_fix": [],
            "requires_reanalysis": False,
        }

    harness = _SoleSupervisorHarness()
    monkeypatch.setattr(harness, "_vision_figure_review", _review)
    figure = _figure()

    review = await harness._supervisor_figure_review(figure)

    assert review["approved"] is False
    assert review["feedback"] == "Labels are still unreadable."
    assert review["suggestions"] == ["Increase label size."]


@pytest.mark.asyncio
async def test_backup_callback_preserves_approval_and_must_fix_together(monkeypatch):
    _patch_vision(monkeypatch, callbacks_module, {
        "approved": " TRUE ",
        "quality_score": 9,
        "must_fix": ["Remove the overlapping legend."],
        "requires_reanalysis": "false",
    })

    review = await _CallbackHarness()._vision_figure_review(
        _ReviewAgent(), _figure(), "prompt", "image",
    )

    assert review["approved"] is True
    assert review["must_fix"] == ["Remove the overlapping legend."]
    assert review["requires_reanalysis"] is False
    assert review.get("review_unavailable") is not True


@pytest.mark.asyncio
async def test_pi_review_preserves_approval_and_must_fix_together(monkeypatch):
    _patch_vision(monkeypatch, pi_figures, {
        "approved": True,
        "quality_score": 9,
        "must_fix": ["Remove the overlapping legend."],
        "requires_reanalysis": False,
    })
    state = AnalysisState(
        user_id="u", name="Project", initial_instruction="Inspect the result",
    )

    review = await _PIHarness().review_figure(state, _figure(), "image")

    assert review["approved"] is True
    assert review["must_fix"] == ["Remove the overlapping legend."]
    assert review.get("review_unavailable") is not True


def test_approved_and_must_fix_are_both_preserved_for_the_producer():
    review, error = parse_figure_review_response({
        "approved": True,
        "quality_score": 9,
        "must_fix": ["Do not publish while this remains."],
        "requires_reanalysis": False,
    })

    assert error is None
    assert review["approved"] is True
    assert review["must_fix"] == ["Do not publish while this remains."]


def test_shared_parser_rejects_ambiguous_booleans():
    for payload in (
        {"approved": None},
        {"approved": 1},
        {"approved": "yes"},
        {"approved": True, "requires_reanalysis": None},
        {"approved": True, "requires_reanalysis": 0},
    ):
        review, error = parse_figure_review_response(payload)
        assert review is None
        assert error

    review, error = parse_figure_review_response({"approved": True})
    assert error is None
    assert review["requires_reanalysis"] is False
