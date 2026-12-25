"""Chat synthesis receives failures and historical provenance alongside summaries."""

from types import SimpleNamespace

import pytest

from backend.models.schemas import AnalysisStep
from backend.routes.chat_parts.delegation import (
    _build_execution_context,
    _build_synthesis_prompt,
)
from backend.routes.chat_parts import delegation_flow
from backend.utils.context_budget import DEFAULT_COMPLETION_RESERVE, resolve_ceiling


@pytest.mark.parametrize("serialized", [False, True])
@pytest.mark.parametrize("status", ["max_steps_reached", "completed"])
@pytest.mark.parametrize("terminal_error", [False, True])
def test_synthesis_preserves_failed_attempts_stop_status_and_historical_scores(
    serialized, status, terminal_error,
):
    steps = [
        AnalysisStep(step_number=3, step_type="report_findings",
                     findings_summary="The final computation used normalized data.",
                     evidence_execution_ids=["retry"]),
        AnalysisStep(step_number=4, step_type="tool_error", text_content="Annotation callback failed"),
        AnalysisStep(step_number=5, step_type="execute_code", code_error="Code validation failed"),
    ]
    result = {
        "status": status, "success": True, "steps_executed": 30,
        "attempt_execution_ids": ["attempt", "retry"], "figures": [],
        "findings": [], "summary": "The analyst says the input is counts.",
        "analysis_log": [step.model_dump() for step in steps] if serialized else steps,
        "code_history": [
            {"id": "attempt", "code": "use_counts()", "execution_status": "failed",
             "error": "Counts unavailable"},
            {"id": "retry", "code": "use_normalized()", "execution_status": "succeeded"},
        ],
        "score_definitions": [{"score_name": "historical_score", "execution_id": "old-execution"}],
    }
    if terminal_error:
        result["error"] = "Delegate stopped before returning final findings."
    elif status == "completed":
        result["findings"] = ["A usable partial observation."]
    prompt = _build_synthesis_prompt("Explain methods", {}, {"bioinformatics": result})
    for expected in (
        result.get("error", result["summary"]),
        "The final computation used normalized data.", "use_counts()", "use_normalized()",
        '"execution_status": "failed"', '"execution_status": "succeeded"', "Counts unavailable",
        f'"status": "{status}"', '"success": true', '"steps_executed": 30',
        '"attempt_execution_ids": [', "Annotation callback failed", "Code validation failed",
        "historical_score", "old-execution", "may predate this delegation",
        "Figure artifacts returned for this delegation:\n[]",
    ):
        assert expected in prompt
    if result["findings"]:
        assert result["findings"][0] in prompt
    assert result["status"] == status


def test_literature_synthesis_keeps_all_pmids_and_uses_larger_summary_limit():
    summary = "Literature report. " + ("A" * 24000)
    references = [
        {"pmid": f"{index:08d}", "title": f"Study {index}"}
        for index in range(120)
    ]
    result = {
        "status": "completed",
        "success": True,
        "report": summary,
        "findings": ["A focused finding."],
        "references": references,
    }

    prompt = _build_synthesis_prompt("Review the literature", {}, {"literature": result})

    assert summary[:24000] in prompt
    assert summary[:24001] not in prompt
    assert "Evidence truncated: 19 characters omitted" in prompt
    for reference in references:
        assert f"PMID {reference['pmid']}" in prompt
        assert reference["title"] in prompt


def _attempt_execution(execution_id, *, code_chars=40):
    return {
        "id": execution_id,
        "round_number": 1,
        "plan_id": "r01-stage1",
        "execution_status": "succeeded",
        "code": f"{execution_id}-CODE-" + ("C" * code_chars),
        "output": f"{execution_id}-OUTPUT-" + ("O" * 300),
        "error": None,
    }


def test_synthesis_bounds_large_history_and_keeps_current_attempt_ids():
    history = [
        {
            "id": f"old-{index}",
            "round_number": 1,
            "plan_id": "r01-stage1",
            "execution_status": "succeeded",
            "code": f"old-code-{index}",
            "output": f"old-output-{index}",
        }
        for index in range(1598)
    ]
    history.extend([
        _attempt_execution("attempt-a", code_chars=3000),
        _attempt_execution("attempt-b", code_chars=3000),
    ])
    result = {
        "status": "completed",
        "success": True,
        "steps_executed": 2,
        "attempt_execution_ids": ["attempt-a", "attempt-b"],
        "code_history": history,
        "figures": [],
        "findings": ["A usable result."],
    }

    prompt = _build_synthesis_prompt(
        "Explain the result", {}, {"bioinformatics": result}, char_budget=30_000,
    )

    assert len(prompt) <= 30_000
    assert "attempt-a" in prompt and "attempt-b" in prompt
    assert "old-0" not in prompt and "old-1597" not in prompt
    assert "omitted" in prompt


def test_execution_context_uses_recent_forty_executions():
    result = {
        "code_history": [
            {
                "id": f"exec-{index}",
                "code": "pass",
                "output": "ok",
            }
            for index in range(50)
        ],
    }

    context = _build_execution_context(result)

    assert "exec-0" not in context and "exec-9" not in context
    assert "exec-10" in context and "exec-49" in context


def test_execution_context_truncates_code_and_output_per_record():
    result = {
        "code_history": [{
            "id": "exec-long",
            "code": "C" * 3000,
            "output": "O" * 3000,
        }],
    }

    context = _build_execution_context(result)

    assert "Evidence truncated: 1000 characters omitted" in context


def test_synthesis_budget_drops_code_then_figure_attempts_and_says_so():
    attempts = [_attempt_execution(f"attempt-{index}", code_chars=3000) for index in range(7)]
    analysis_log = [
        {
            "step_number": index + 1,
            "pub_figure_name": f"fig-{index}",
            "pub_figure_code": "plot()",
            "pub_figure_result": f"FIG-MARKER-{index}-" + ("R" * 1000),
        }
        for index in range(6)
    ]
    result = {
        "status": "completed",
        "success": True,
        "attempt_execution_ids": [attempt["id"] for attempt in attempts],
        "code_history": attempts,
        "analysis_log": analysis_log,
        "figures": [],
        "findings": ["A usable result."],
    }

    full = _build_synthesis_prompt("Explain the result", {}, {"bioinformatics": result})
    assert "attempt-0-CODE-" in full and "FIG-MARKER-0-" in full

    bounded = _build_synthesis_prompt(
        "Explain the result", {}, {"bioinformatics": result}, char_budget=12_000,
    )

    assert len(bounded) <= 12_000
    assert "attempt-0-CODE-" not in bounded
    assert "FIG-MARKER-0-" not in bounded
    assert "execution code omitted" in bounded
    assert "figure attempt records omitted" in bounded


@pytest.mark.parametrize(
    "window,expected_window",
    [
        (262144, 262144),
        (65536, 65536),
        (None, 262144),
        (512, 262144),
    ],
)
def test_synthesis_char_budget_uses_pi_window_and_falls_back(window, expected_window):
    provider = SimpleNamespace(get_context_window=lambda _name: window)

    assert delegation_flow._synthesis_char_budget(provider) == (
        resolve_ceiling(expected_window) * 3
    )


@pytest.mark.parametrize(
    "window", [4096, 8192, 16384, 16897, 17920, 18000, 24000, 32768, 65536, 262144],
)
def test_synthesis_char_budget_reserves_at_most_a_quarter_of_the_window(window):
    provider = SimpleNamespace(get_context_window=lambda _name: window)

    budget = delegation_flow._synthesis_char_budget(provider)

    reserve = min(DEFAULT_COMPLETION_RESERVE, window // 4)
    assert budget == resolve_ceiling(window, completion_reserve=reserve) * 3
    if window >= 4 * DEFAULT_COMPLETION_RESERVE:
        assert budget == resolve_ceiling(window) * 3


def test_synthesis_char_budget_grows_with_the_window():
    budgets = [
        delegation_flow._synthesis_char_budget(
            SimpleNamespace(get_context_window=lambda _name, w=window: w)
        )
        for window in range(4096, 65537, 128)
    ]

    assert budgets == sorted(budgets)


def test_synthesis_char_budget_falls_back_when_provider_has_no_window():
    assert delegation_flow._synthesis_char_budget(SimpleNamespace()) == (
        resolve_ceiling(262144) * 3
    )


def test_synthesis_hard_cap_preserves_head_and_instructions():
    result = {
        "status": "completed",
        "success": True,
        "findings": ["F" * 10_000 for _ in range(50)],
        "figures": [],
    }

    prompt = _build_synthesis_prompt(
        "Explain the markers", {}, {"bioinformatics": result}, char_budget=20_000,
    )

    assert len(prompt) <= 20_000
    assert prompt.startswith("You are the PI Agent.")
    assert "Explain the markers" in prompt
    assert "\n## Instructions\n" in prompt
    assert "Always respond in English" in prompt
    assert "[Prompt truncated to fit the context budget.]" in prompt


def test_synthesis_prompt_service_is_the_shared_implementation():
    from backend.routes.chat_parts import delegation
    from backend.services import chat_synthesis_prompt

    assert delegation._build_synthesis_prompt is chat_synthesis_prompt._build_synthesis_prompt
    assert delegation._build_execution_context is chat_synthesis_prompt._build_execution_context

    class SmallWindowProvider:
        def get_context_window(self, _agent_name):
            return 4096

    assert delegation_flow._synthesis_char_budget(SmallWindowProvider()) == int(
        resolve_ceiling(4096, completion_reserve=1024) * 3.0
    )


def test_synthesis_hard_cap_keeps_instructions_when_request_exceeds_budget():
    result = {
        "status": "completed",
        "success": True,
        "findings": [],
        "figures": [],
    }

    prompt = _build_synthesis_prompt(
        "Q" * 50_000, {}, {"bioinformatics": result}, char_budget=20_000,
    )

    assert len(prompt) <= 20_000
    assert prompt.startswith("You are the PI Agent.")
    assert "\n## Instructions\n" in prompt
    assert "Always respond in English" in prompt
    assert "[Prompt truncated to fit the context budget.]" in prompt


def test_unbounded_prompt_matches_bounded_layout():
    result = {
        "status": "completed",
        "success": True,
        "code_history": [{
            "id": "exec-layout",
            "code": "render_layout_code()",
            "output": "layout-output-marker",
        }],
        "figures": [{"name": "figure-one"}],
        "findings": ["A key finding."],
        "summary": "Summary text.",
    }
    prompt = _build_synthesis_prompt(
        "Explain the markers", {}, {"bioinformatics": result},
    )

    for expected in (
        "## User's Request",
        "## Available Figure References",
        "Key Findings:",
        "## Instructions",
        "render_layout_code()",
        "layout-output-marker",
    ):
        assert expected in prompt
    assert prompt == _build_synthesis_prompt(
        "Explain the markers", {}, {"bioinformatics": result}, char_budget=10**9,
    )
