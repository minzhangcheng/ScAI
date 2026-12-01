"""B5 entry-boundary and stopping-sequence regressions.

These tests deliberately use counting doubles and synthetic PubMed records.
No live model, network or literature service is contacted.
"""

import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.agents.literature.pubmed import next_action
from backend.agents.literature_agent import LiteratureAgent
from backend.models.schemas import AnalysisState
from backend.utils.llm_client import UpstreamExhaustedError
from backend.workflow.agent_nodes import literature_node as literature_node_module
from backend.workflow.agent_nodes.literature_node import LiteratureNodeMixin


class _CountingLiteratureAgent:
    """A literature agent whose model/PubMed calls are simple counters."""

    literature_mode = "disabled"

    def __init__(self):
        self.model_calls = 0
        self.pubmed_calls = 0

    def is_literature_disabled(self, state=None, mode_override=None):
        return True

    def effective_mode(self, state=None, mode_override=None):
        return "disabled"

    def disabled_literature_result(self, topic=""):
        return {
            "status": "disabled",
            "report": "本轮文献验证已禁用 (literature verification is disabled).",
            "retrieval_activity": {
                "protocol": "disabled",
                "requested": False,
                "executed": False,
                "confirmed": False,
                "source_record_count": 0,
            },
        }


@pytest.mark.asyncio
async def test_ordinary_scheduling_disabled_precedes_cache_and_model_calls(monkeypatch):
    host = LiteratureNodeMixin()
    host.session_id = "ordinary-disabled"
    host.literature_agent = _CountingLiteratureAgent()
    host._require_core_agent = AsyncMock()
    host._send_message = AsyncMock()

    def _cache_must_not_be_read(*_args, **_kwargs):
        raise AssertionError("the ordinary entry read the round cache while disabled")

    monkeypatch.setattr(literature_node_module, "cache_hit", _cache_must_not_be_read)
    state = {
        "analysis_state": AnalysisState(user_id="u", initial_instruction="objective"),
        "biochemistry_result": {"findings": ["measured biochemistry"]},
        "bioinformatics_result": {"findings": ["measured bioinformatics"]},
    }

    result = await host._literature_research.__wrapped__(host, state)

    assert result["literature_result"]["status"] == "disabled"
    assert "disabled" in result["literature_result"]["reason"].lower()
    assert result["literature_result"]["retrieval_activity"][0]["executed"] is False
    # Existing non-literature science survives the disabled literature round.
    assert result["biochemistry_result"]["findings"] == ["measured biochemistry"]
    assert result["bioinformatics_result"]["findings"] == ["measured bioinformatics"]
    host._require_core_agent.assert_not_awaited()
    assert host.literature_agent.model_calls == 0
    assert host.literature_agent.pubmed_calls == 0


@pytest.mark.asyncio
async def test_direction_entry_disabled_does_not_plan_or_search():
    agent = LiteratureAgent.__new__(LiteratureAgent)
    agent.literature_mode = "disabled"
    agent._pubmed_search = AsyncMock()
    agent._extract_session_cached_pubmed_articles = lambda *args, **kwargs: (
        (_ for _ in ()).throw(AssertionError("session cache was read while disabled"))
    )
    state = AnalysisState(user_id="u")
    candidates = [{"direction_id": "d1", "direction": "Direction"}]
    plan = AsyncMock()
    review = AsyncMock()

    results = await agent.evaluate_direction_literature_search(
        candidates, state, pi_plan_fn=plan, pi_review_fn=review,
    )

    assert results[0]["status"] == "skipped"
    assert results[0]["source_types"] == []
    assert results[0]["retrieval_activity"]["executed"] is False
    plan.assert_not_awaited()
    review.assert_not_awaited()
    agent._pubmed_search.assert_not_awaited()

    novelty = await agent.evaluate_direction_novelty_candidates(candidates, state)
    assert novelty[0]["status"] == "skipped"
    agent._pubmed_search.assert_not_awaited()


@pytest.mark.asyncio
async def test_integration_literature_entry_disabled_does_not_research():
    agent = LiteratureAgent.__new__(LiteratureAgent)
    agent.literature_mode = "disabled"
    agent._do_research = AsyncMock()

    notice = await agent.integration_literature_search(
        AnalysisState(user_id="u", initial_instruction="objective"),
        "existing integration findings",
    )

    assert "disabled" in notice.lower()
    agent._do_research.assert_not_awaited()


@pytest.mark.asyncio
async def test_ordinary_upstream_exhaustion_is_not_degraded_to_quick_search():
    agent = LiteratureAgent.__new__(LiteratureAgent)
    agent.literature_mode = "pubmed_llm"
    agent._multi_round_pubmed = AsyncMock(
        side_effect=UpstreamExhaustedError("upstream exhausted", agent_name="literature")
    )
    agent._quick_search = AsyncMock()

    with pytest.raises(UpstreamExhaustedError):
        await agent._do_research("topic", AnalysisState(user_id="u"))

    agent._quick_search.assert_not_awaited()


class _StopSequenceAgent(LiteratureAgent):
    """Minimal PubMed loop with synthetic articles and no model dependency."""

    def __init__(self, articles=None, *, max_rounds=3, max_articles=200):
        self.literature_mode = "pubmed_llm"
        self.reports = []
        self.max_search_rounds = max_rounds
        self.search_wall_clock_seconds = 600
        self.max_articles_per_topic = max_articles
        self.max_sufficiency_evaluations = 8
        self.plateau_rounds = 4
        self.plateau_min_new_articles = 0
        self.seed_query_articles = 20
        self.post_triage_refinement_rounds = 2
        self.annotation_synthesis_max_articles = 40
        self.articles = list(articles or [])
        self.queries = []

    async def _validate_and_degrade_query(self, query, _topic, **kwargs):
        self.queries.append(query)
        return query, [dict(article) for article in self.articles]

    async def _pubmed_search(self, query, max_results=20):
        self.queries.append(query)
        return [dict(article) for article in self.articles]

    async def _synthesize_pubmed_results(self, _topic, _articles, **_kwargs):
        return "synthetic source-backed synthesis"

    async def _extract_findings(self, _report):
        return []


def _article(pmid="1", title="Synthetic record"):
    return {
        "pmid": pmid,
        "title": title,
        "abstract": "Synthetic abstract for the stopping-sequence test.",
        "year": "2024",
        "authors": "A Author",
        "journal": "J",
    }


async def _run_sequence(
    evaluate,
    *,
    articles=None,
    max_rounds=3,
    max_articles=200,
    deadline_override=None,
):
    agent = _StopSequenceAgent(
        articles=[_article()] if articles is None else articles,
        max_rounds=max_rounds,
        max_articles=max_articles,
    )
    state = AnalysisState(user_id="u")
    result = await agent._multi_round_pubmed(
        "topic",
        state,
        initial_query="q1",
        evaluate_fn=evaluate,
        research_context="context",
        planned_queries=["q1"],
        deadline_override=deadline_override,
    )
    return agent, result


@pytest.mark.asyncio
async def test_stop_table_sufficient_is_the_only_sufficient_sequence():
    review = AsyncMock(return_value={
        "search_exhausted": False,
        "sufficient": True,
        "evidence_strength": "strong",
        "reasoning": "direct evidence",
        "refined_query": "",
        "missing_aspects": [],
    })
    agent, result = await _run_sequence(review)

    assert agent.queries == ["q1"]
    assert result["search_meta"]["stop_reason"] == "sufficient"
    assert result["search_meta"]["evidence_sufficient"] is True
    assert result["search_meta"]["search_decisions"][-1]["evidence_sufficient"] is True


@pytest.mark.asyncio
async def test_stop_table_same_target_with_new_query_continues_once():
    review = AsyncMock(side_effect=[
        {
            "search_exhausted": False,
            "sufficient": False,
            "evidence_strength": "sparse",
            "reasoning": "gap remains",
            "refined_query": "q2",
            "missing_aspects": ["same unresolved target"],
        },
        {
            "search_exhausted": False,
            "sufficient": True,
            "evidence_strength": "moderate",
            "reasoning": "covered",
            "refined_query": "",
            "missing_aspects": [],
        },
    ])
    agent, result = await _run_sequence(review)

    assert agent.queries == ["q1", "q2"]
    decisions = result["search_meta"]["search_decisions"]
    assert [item["stop_reason"] for item in decisions] == [None, "sufficient"]
    assert decisions[0]["target"] == "same unresolved target"
    assert decisions[0]["next_query"] == "q2"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("evaluation", "expected_reason"),
    [
        (
            {"search_exhausted": True, "sufficient": False,
             "evidence_strength": "sparse", "refined_query": "",
             "missing_aspects": []},
            "search_exhausted",
        ),
        (
            {"search_exhausted": False, "sufficient": False,
             "evidence_strength": "sparse", "refined_query": "Q1",
             "missing_aspects": ["gap"]},
            "query_stagnation",
        ),
        (
            {"search_exhausted": False, "sufficient": False,
             "evidence_strength": "sparse", "refined_query": "",
             "missing_aspects": ["gap"]},
            "empty_query",
        ),
        (
            {"search_exhausted": False, "sufficient": "not-a-boolean",
             "refined_query": "q2", "missing_aspects": ["gap"]},
            "evaluation_failed",
        ),
    ],
    ids=["exhausted", "repeated", "empty", "ambiguous"],
)
@pytest.mark.asyncio
async def test_stop_table_stalled_rows_do_not_execute_an_extra_query(
    evaluation, expected_reason,
):
    review = AsyncMock(return_value=evaluation)
    agent, result = await _run_sequence(review)

    assert agent.queries == ["q1"]
    assert result["search_meta"]["stop_reason"] == expected_reason
    assert result["search_meta"]["evidence_sufficient"] is False


@pytest.mark.asyncio
async def test_stop_table_evaluation_failure_keeps_retained_sources_unassessed():
    review = AsyncMock(side_effect=ValueError("unreadable evaluator"))
    agent, result = await _run_sequence(review)

    assert agent.queries == ["q1"]
    assert result["search_meta"]["stop_reason"] == "evaluation_failed"
    assert result["search_meta"]["evaluation_failed"] is True
    assert result["search_meta"]["evidence_sufficient"] is False
    assert result["references"][0]["pmid"] == "1"


@pytest.mark.asyncio
async def test_stop_table_article_budget_stops_before_another_model_call():
    review = AsyncMock(return_value={
        "search_exhausted": False, "sufficient": False,
        "refined_query": "q2", "missing_aspects": ["gap"],
    })
    agent, result = await _run_sequence(
        review, articles=[_article("1"), _article("2")], max_articles=1,
    )

    assert agent.queries == ["q1"]
    review.assert_not_awaited()
    assert result["search_meta"]["stop_reason"] == "article_budget"
    assert result["search_meta"]["evidence_sufficient"] is False


@pytest.mark.asyncio
async def test_stop_table_max_rounds_and_wall_clock_never_claim_sufficiency():
    review = AsyncMock(return_value={
        "search_exhausted": False, "sufficient": False,
        "refined_query": "q2", "missing_aspects": ["gap"],
    })
    agent, result = await _run_sequence(review, max_rounds=1)
    assert agent.queries == ["q1"]
    assert result["search_meta"]["stop_reason"] == "max_search_rounds"
    assert result["search_meta"]["evidence_sufficient"] is False

    deadline_review = AsyncMock()
    agent, result = await _run_sequence(
        deadline_review, deadline_override=time.monotonic() - 1.0,
    )
    assert agent.queries == []
    deadline_review.assert_not_awaited()
    assert result["search_meta"]["stop_reason"] == "wall_clock_budget"
    assert result["search_meta"]["evidence_sufficient"] is False
    assert result["retrieval_activity"]["executed"] is False


def test_next_action_empty_target_never_continues():
    action = next_action(
        {"sufficient": False, "refined_query": "new query"},
        target="",
        budget_remaining=30,
    )
    assert action["stop_reason"] == "no_unresolved_target"
    assert action["evidence_sufficient"] is False
