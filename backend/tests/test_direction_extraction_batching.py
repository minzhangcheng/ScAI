"""Direction-literature extraction batches articles and resumes after a timeout."""

import asyncio
import time
from unittest.mock import MagicMock

import pytest

from backend.agents.literature.direction_novelty import DIRECTION_EXTRACTION_BATCH
from backend.agents.literature_agent import LiteratureAgent
from backend.models.schemas import (
    AnalysisState,
    DirectionLiteratureExtraction,
    DirectionLiteratureInProgress,
    DirectionSearchExecution,
    DirectionSearchTask,
)
from backend.utils.llm_client import UpstreamExhaustedError


def _agent() -> LiteratureAgent:
    provider = MagicMock()
    provider.get_model.return_value = "test/model"
    provider.get_system_prompt.return_value = ""
    provider.get_temperature.return_value = 0.1
    provider.get_llm_client.return_value = MagicMock()
    provider.get_config_revision.return_value = 0
    provider.get_context_window.return_value = 8192
    provider.get_vision_setting.return_value = False
    agent = LiteratureAgent(settings_provider=provider)
    agent.set_session("direction-test")
    return agent


def _task() -> DirectionSearchTask:
    return DirectionSearchTask.model_validate({
        "task_id": "t1",
        "direction_id": "d1",
        "evidence_question": "Does the proposed link have prior evidence?",
        "concept_groups": [
            {"group_id": "mechanism", "terms": [
                {"text": "Gene A", "field": "tiab"},
            ]},
        ],
    })


def _checkpoint() -> DirectionLiteratureInProgress:
    return DirectionLiteratureInProgress(
        gate_id="gate-1",
        phase="exploration",
        candidate_ids=["d1"],
    )


def _articles(count: int = 20):
    return [
        {"pmid": str(index), "title": f"Study {index}", "abstract": f"Abstract {index}"}
        for index in range(1, count + 1)
    ]


async def _run_task(agent, checkpoint, task, *, query="gene a and gene b"):
    await agent._execute_direction_task(
        checkpoint,
        task,
        query,
        {"direction_id": "d1", "direction": "Direction"},
        AnalysisState(user_id="u", initial_instruction="objective"),
        deadline=time.monotonic() + 600,
        batch="initial",
        query_timeout_seconds=120,
        plan_hash="plan-hash",
    )


@pytest.mark.asyncio
async def test_direction_extraction_batches_articles(monkeypatch):
    agent = _agent()
    task = _task()
    checkpoint = _checkpoint()
    batches = []

    async def search(query, max_results=20):
        return _articles()

    async def extract(candidate, task_arg, articles):
        pmids = [str(article["pmid"]) for article in articles]
        batches.append(pmids)
        return [
            DirectionLiteratureExtraction(
                pmid=pmid, task_ids=[task_arg.task_id], finding=f"Finding {pmid}",
            )
            for pmid in pmids
        ], []

    monkeypatch.setattr(agent, "_pubmed_search", search)
    monkeypatch.setattr(agent, "_extract_direction_search_articles", extract)

    await _run_task(agent, checkpoint, task)

    assert DIRECTION_EXTRACTION_BATCH == 6
    assert len(batches) == 4
    assert all(len(batch) <= DIRECTION_EXTRACTION_BATCH for batch in batches)
    assert [pmid for batch in batches for pmid in batch] == [
        str(index) for index in range(1, 21)
    ]
    assert {item.pmid for item in checkpoint.extractions} == {
        str(index) for index in range(1, 21)
    }
    execution = checkpoint.task_executions[0]
    assert execution.extracted_pmids == [str(index) for index in range(1, 21)]
    assert execution.status == "completed"


@pytest.mark.asyncio
async def test_direction_extraction_resumes_after_batch_timeout(monkeypatch):
    agent = _agent()
    task = _task()
    checkpoint = _checkpoint()
    batches = []
    attempts = {"count": 0}

    async def search(query, max_results=20):
        return _articles()

    async def extract(candidate, task_arg, articles):
        pmids = [str(article["pmid"]) for article in articles]
        attempts["count"] += 1
        if attempts["count"] == 2:
            raise UpstreamExhaustedError(
                "batch timed out", agent_name="literature", failure_kind="timeout",
            )
        batches.append(pmids)
        return [
            DirectionLiteratureExtraction(
                pmid=pmid, task_ids=[task_arg.task_id], finding=f"Finding {pmid}",
            )
            for pmid in pmids
        ], []

    monkeypatch.setattr(agent, "_pubmed_search", search)
    monkeypatch.setattr(agent, "_extract_direction_search_articles", extract)

    state = AnalysisState(user_id="u", initial_instruction="objective")
    with pytest.raises(UpstreamExhaustedError):
        await agent._execute_direction_task(
            checkpoint,
            task,
            "gene a and gene b",
            {"direction_id": "d1", "direction": "Direction"},
            state,
            deadline=time.monotonic() + 600,
            batch="initial",
            query_timeout_seconds=120,
            plan_hash="plan-hash",
        )

    assert batches == [[str(index) for index in range(1, 7)]]
    first_execution = checkpoint.task_executions[0]
    assert first_execution.extracted_pmids == [str(index) for index in range(1, 7)]

    restored = agent._load_direction_checkpoint(
        state, "gate-1", [{"direction_id": "d1"}], "exploration",
    )
    assert restored.task_executions[0].extracted_pmids == [
        str(index) for index in range(1, 7)
    ]

    await agent._execute_direction_task(
        restored,
        task,
        "gene a and gene b",
        {"direction_id": "d1", "direction": "Direction"},
        state,
        deadline=time.monotonic() + 600,
        batch="initial",
        query_timeout_seconds=120,
        plan_hash="plan-hash",
    )

    assert batches == [
        [str(index) for index in range(1, 7)],
        [str(index) for index in range(7, 13)],
        [str(index) for index in range(13, 19)],
        ["19", "20"],
    ]
    resumed = restored.task_executions[0]
    assert resumed.extracted_pmids == [str(index) for index in range(1, 21)]
    assert resumed.status == "completed"
    assert {item.pmid for item in restored.extractions} == {
        str(index) for index in range(1, 21)
    }


def test_legacy_execution_without_extracted_pmids_loads():
    execution = DirectionSearchExecution.model_validate({
        "task_id": "t1",
        "direction_id": "d1",
        "compiled_query": "gene a",
        "status": "completed",
        "returned_count": 20,
        "total_hit_count": None,
        "duplicate_count": 0,
        "retrieved_pmids": ["1"],
        "error": None,
        "elapsed_seconds": 1.0,
        "budget_limitation": "",
        "batch": "initial",
    })

    assert execution.extracted_pmids == []


@pytest.mark.asyncio
async def test_batch_with_limitations_is_retried(monkeypatch):
    agent = _agent()
    task = _task()
    checkpoint = _checkpoint()
    batches = []
    calls = {"count": 0}

    async def search(query, max_results=20):
        return _articles(12)

    async def extract(candidate, task_arg, articles):
        calls["count"] += 1
        pmids = [str(article["pmid"]) for article in articles]
        batches.append(pmids)
        if calls["count"] == 1:
            return [], [
                "Literature extraction response was not valid JSON; raw inventory retained."
            ]
        return [
            DirectionLiteratureExtraction(
                pmid=pmid,
                task_ids=[task_arg.task_id],
                finding=f"Finding {pmid}",
            )
            for pmid in pmids
        ], []

    monkeypatch.setattr(agent, "_pubmed_search", search)
    monkeypatch.setattr(agent, "_extract_direction_search_articles", extract)

    await _run_task(agent, checkpoint, task)

    execution = checkpoint.task_executions[0]
    assert execution.extracted_pmids == [str(index) for index in range(7, 13)]
    assert execution.status == "partial"
    assert batches == [
        [str(index) for index in range(1, 7)],
        [str(index) for index in range(7, 13)],
    ]

    await _run_task(agent, checkpoint, task)

    assert batches == [
        [str(index) for index in range(1, 7)],
        [str(index) for index in range(7, 13)],
        [str(index) for index in range(1, 7)],
    ]
    assert set(execution.extracted_pmids) == {
        str(index) for index in range(1, 13)
    }
    assert len(execution.extracted_pmids) == 12
    assert execution.status == "completed"
    assert {item.pmid for item in checkpoint.extractions} == {
        str(index) for index in range(1, 13)
    }


def test_extracted_pmids_accepts_up_to_256():
    pmids = [str(index) for index in range(200)]
    execution = DirectionSearchExecution.model_validate({
        "task_id": "t1",
        "direction_id": "d1",
        "extracted_pmids": pmids,
    })

    assert execution.extracted_pmids == pmids


def test_article_pmid_strips_and_falls_back_to_pubmed_id():
    agent = _agent()

    assert agent._article_pmid({"pmid": " 123 "}) == "123"
    assert agent._article_pmid({"pubmed_id": " 456 "}) == "456"
    assert agent._article_pmid({"pmid": "", "pubmed_id": " 789 "}) == "789"
    assert agent._article_pmid({"pmid": "  ", "pubmed_id": " 789 "}) == ""
    assert agent._article_pmid({"pmid": " 1 ", "pubmed_id": "2"}) == "1"
    assert agent._article_pmid({}) == ""
    assert agent._direction_article_from_raw(
        {"pubmed_id": " 9 ", "title": "Study"}, source="new_search",
        task_id="t1", query="q",
    ).pmid == "9"


@pytest.mark.asyncio
async def test_direction_extraction_batches_run_with_bounded_concurrency(monkeypatch):
    agent = _agent()
    task = _task()
    checkpoint = _checkpoint()
    batches = []
    active = {"now": 0, "max": 0}

    async def search(query, max_results=20):
        return _articles()

    async def extract(candidate, task_arg, articles):
        active["now"] += 1
        active["max"] = max(active["max"], active["now"])
        try:
            await asyncio.sleep(0.02)
            pmids = [agent._article_pmid(article) for article in articles]
            batches.append(tuple(pmids))
            return [
                DirectionLiteratureExtraction(
                    pmid=pmid, task_ids=[task_arg.task_id], finding=f"Finding {pmid}",
                )
                for pmid in pmids
            ], []
        finally:
            active["now"] -= 1

    monkeypatch.setattr(agent, "_pubmed_search", search)
    monkeypatch.setattr(agent, "_extract_direction_search_articles", extract)

    await _run_task(agent, checkpoint, task)

    assert active["max"] == 2
    assert set(batches) == {
        tuple(str(index) for index in range(start, end))
        for start, end in ((1, 7), (7, 13), (13, 19), (19, 21))
    }
    execution = checkpoint.task_executions[0]
    assert execution.extracted_pmids == [str(index) for index in range(1, 21)]
    assert execution.status == "completed"


@pytest.mark.asyncio
async def test_direction_extraction_saves_checkpoint_once_after_batches(monkeypatch):
    agent = _agent()
    task = _task()
    checkpoint = _checkpoint()
    saves = []

    async def search(query, max_results=20):
        return _articles()

    async def extract(candidate, task_arg, articles):
        pmids = [agent._article_pmid(article) for article in articles]
        return [
            DirectionLiteratureExtraction(
                pmid=pmid, task_ids=[task_arg.task_id], finding=f"Finding {pmid}",
            )
            for pmid in pmids
        ], []

    def spy_save(state, saved_checkpoint):
        saves.append(saved_checkpoint.gate_id)

    monkeypatch.setattr(agent, "_pubmed_search", search)
    monkeypatch.setattr(agent, "_extract_direction_search_articles", extract)
    monkeypatch.setattr(agent, "_save_direction_checkpoint", spy_save)

    await _run_task(agent, checkpoint, task)

    assert saves == ["gate-1"]


@pytest.mark.asyncio
async def test_direction_extraction_deadline_leaves_remaining_articles_resumable(monkeypatch):
    agent = _agent()
    task = _task()
    checkpoint = _checkpoint()
    batches = []

    async def search(query, max_results=20):
        return _articles()

    async def extract(candidate, task_arg, articles):
        await asyncio.sleep(0.35)
        pmids = [agent._article_pmid(article) for article in articles]
        batches.append(pmids)
        return [
            DirectionLiteratureExtraction(
                pmid=pmid, task_ids=[task_arg.task_id], finding=f"Finding {pmid}",
            )
            for pmid in pmids
        ], []

    monkeypatch.setattr(agent, "_pubmed_search", search)
    monkeypatch.setattr(agent, "_extract_direction_search_articles", extract)
    state = AnalysisState(user_id="u", initial_instruction="objective")

    with pytest.raises(UpstreamExhaustedError):
        await agent._execute_direction_task(
            checkpoint,
            task,
            "gene a and gene b",
            {"direction_id": "d1", "direction": "Direction"},
            state,
            deadline=time.monotonic() + 0.3,
            batch="initial",
            query_timeout_seconds=120,
            plan_hash="plan-hash",
        )

    assert batches == [
        [str(index) for index in range(1, 7)],
        [str(index) for index in range(7, 13)],
    ]
    execution = checkpoint.task_executions[0]
    assert execution.extracted_pmids == [str(index) for index in range(1, 13)]
    assert execution.status == "partial"
    restored = agent._load_direction_checkpoint(
        state, "gate-1", [{"direction_id": "d1"}], "exploration",
    )
    assert restored.task_executions[0].extracted_pmids == [
        str(index) for index in range(1, 13)
    ]

    await agent._execute_direction_task(
        restored,
        task,
        "gene a and gene b",
        {"direction_id": "d1", "direction": "Direction"},
        state,
        deadline=time.monotonic() + 600,
        batch="initial",
        query_timeout_seconds=120,
        plan_hash="plan-hash",
    )

    assert batches == [
        [str(index) for index in range(1, 7)],
        [str(index) for index in range(7, 13)],
        [str(index) for index in range(13, 19)],
        ["19", "20"],
    ]
    resumed = restored.task_executions[0]
    assert resumed.extracted_pmids == [str(index) for index in range(1, 21)]
    assert resumed.status == "completed"


@pytest.mark.asyncio
async def test_successful_batches_after_failed_batch_are_committed(monkeypatch):
    agent = _agent()
    task = _task()
    checkpoint = _checkpoint()

    async def search(query, max_results=20):
        return _articles(12)

    async def extract(candidate, task_arg, articles):
        pmids = [str(article["pmid"]) for article in articles]
        if pmids[0] == "1":
            await asyncio.sleep(0.05)
            raise UpstreamExhaustedError(
                "batch timed out", agent_name="literature", failure_kind="timeout",
            )
        return [
            DirectionLiteratureExtraction(
                pmid=pmid, task_ids=[task_arg.task_id], finding=f"Finding {pmid}",
            )
            for pmid in pmids
        ], []

    monkeypatch.setattr(agent, "_pubmed_search", search)
    monkeypatch.setattr(agent, "_extract_direction_search_articles", extract)

    state = AnalysisState(user_id="u", initial_instruction="objective")
    with pytest.raises(UpstreamExhaustedError):
        await _run_task_with_state(agent, checkpoint, task, state)

    execution = checkpoint.task_executions[0]
    assert execution.extracted_pmids == [str(index) for index in range(7, 13)]
    assert {item.pmid for item in checkpoint.extractions} == {
        str(index) for index in range(7, 13)
    }


async def _run_task_with_state(agent, checkpoint, task, state):
    await agent._execute_direction_task(
        checkpoint,
        task,
        "gene a and gene b",
        {"direction_id": "d1", "direction": "Direction"},
        state,
        deadline=time.monotonic() + 600,
        batch="initial",
        query_timeout_seconds=120,
        plan_hash="plan-hash",
    )
