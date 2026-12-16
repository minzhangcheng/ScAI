"""Pure bulk RNA-seq sessions must not run cell annotation.

The executor treats ``annotate_clusters`` as mandatory in the exploration phase
and opens the human confirmation gate whenever the model calls it.  A bulk-only
session has no cells to annotate, so the call is inapplicable: it must be
answered without a gate, and a report submitted without it must not be flagged
as missing a mandatory step.
"""

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.agents import bioinformatics_agent as bio_facade
from backend.agents.bioinformatics import (
    executor_collaboration,
    executor_loop,
    executor_report_gates,
)
from backend.agents.bioinformatics.executor_collaboration import ToolAction
from backend.models.schemas import (
    DATA_TYPE_BULK_RNASEQ,
    DATA_TYPE_SCRNASEQ,
    AnalysisPhase,
    AnalysisState,
    DataFile,
)

CONFIRMED = {
    "status": "confirmed",
    "annotations": {"0": {"cell_type": "Hepatocyte", "confidence": "high"}},
    "tissue_summary": "bulk sample",
}


def _state(*data_types: str) -> AnalysisState:
    state = AnalysisState(id="bulk-only-annotation", user_id="owner")
    state.data_files = [
        DataFile(
            filename=f"file{index}.h5ad",
            file_path=f"/tmp/file{index}.h5ad",
            section="sequencing",
            data_type=data_type,
        )
        for index, data_type in enumerate(data_types)
    ]
    return state


@pytest.mark.parametrize(
    ("data_types", "expected"),
    [
        pytest.param((DATA_TYPE_BULK_RNASEQ,), False, id="bulk-only"),
        pytest.param((DATA_TYPE_SCRNASEQ,), True, id="single-cell"),
        pytest.param(
            (DATA_TYPE_BULK_RNASEQ, DATA_TYPE_SCRNASEQ), True, id="mixed"
        ),
        pytest.param((DATA_TYPE_BULK_RNASEQ, "loom"), True, id="bulk-and-loom"),
        pytest.param((), True, id="no-sequencing-data"),
    ],
)
def test_cell_annotation_applies_only_with_single_cell_data(data_types, expected):
    assert executor_collaboration.cell_annotation_applies(_state(*data_types)) is expected


@pytest.fixture
def bound_collaboration(monkeypatch):
    executor_collaboration.bind_facade(bio_facade)
    from backend.services import marker_priors

    monkeypatch.setattr(
        executor_collaboration,
        "_get_marker_db",
        lambda: SimpleNamespace(usable=lambda: True, reload=lambda: None),
    )
    monkeypatch.setattr(marker_priors, "top_up_missing_tables", lambda db: False)


@pytest.mark.asyncio
async def test_bulk_only_annotate_clusters_does_not_open_gate(bound_collaboration):
    state = _state(DATA_TYPE_BULK_RNASEQ)
    callback = AsyncMock(return_value=CONFIRMED)
    agent = SimpleNamespace(
        annotate_clusters_callback=callback,
        _current_analysis_state=state,
        _sanitize_cluster_markers=lambda markers: markers,
        resolve_analysis_source_metadata=AsyncMock(
            return_value={
                "var": "adata",
                "cluster_key": "leiden",
                "partition_digest": "digest",
            }
        ),
        _notify=AsyncMock(),
        pending_tool_checkpoint=None,
        sandbox=None,
        analysis_context={},
        marker_db_intervention_callback=None,
    )
    context = SimpleNamespace(
        agent=agent,
        state=state,
        messages=[],
        analysis_log=[],
        step_count=1,
        agent_reasoning="annotate the clusters",
        planning_stage="full",
        resolved_adata_source_context={},
        save_checkpoint=MagicMock(),
        has_substantive_work=False,
    )
    tool_call = SimpleNamespace(
        id="call-annotate",
        arguments={
            "cluster_markers": {"0": ["GeneA"]},
            "tissue": "liver",
            "organism": "human",
        },
    )

    result = await executor_collaboration.handle_annotate_clusters(
        context, tool_call
    )

    assert result is ToolAction.CONTINUE
    callback.assert_not_awaited()
    assert context.messages[-1]["tool_call_id"] == "call-annotate"
    assert "single-cell data only" in context.messages[-1]["content"]


def _report_context(state):
    executor_report_gates.bind_facade(bio_facade)
    agent = SimpleNamespace(_normalize_report_finding_records=lambda args: [])
    return SimpleNamespace(
        agent=agent,
        state=state,
        messages=[],
        analysis_log=[],
        step_count=1,
        agent_reasoning="report",
        annotation_completed=executor_loop.annotation_completed_for(state, []),
    )


def _report_call():
    return SimpleNamespace(id="call-report", arguments={})


@pytest.mark.asyncio
async def test_bulk_only_report_without_annotation_has_no_missing_flag(caplog):
    state = _state(DATA_TYPE_BULK_RNASEQ)
    state.analysis_phase = AnalysisPhase.EXPLORATION
    with caplog.at_level(logging.WARNING):
        await executor_report_gates.prepare_report_attempt(
            _report_context(state), _report_call()
        )

    assert "submitted before annotate_clusters" not in caplog.text


@pytest.mark.asyncio
async def test_single_cell_report_without_annotation_still_flags(caplog):
    state = _state(DATA_TYPE_SCRNASEQ)
    state.analysis_phase = AnalysisPhase.EXPLORATION
    with caplog.at_level(logging.WARNING):
        await executor_report_gates.prepare_report_attempt(
            _report_context(state), _report_call()
        )

    assert "submitted before annotate_clusters" in caplog.text
