"""Validation/supplementary transcript and marker behavior."""
import json
from types import SimpleNamespace

import pytest

from backend.agents.bioinformatics.validation import _bounded_transcript
from backend.services.working_memory.budget import join_bounded_transcript


def test_validation_helper_keeps_more_than_last_three_when_they_fit():
    transcript = [f"entry {i} " + ("x" * 100) for i in range(10)]
    prompt = _bounded_transcript(transcript)
    assert "entry 0" in prompt
    assert "entry 9" in prompt


def test_over_budget_transcript_has_omission_marker_and_newest_entry():
    transcript = [f"entry {i} " + ("y" * 2000) for i in range(30)]
    prompt = join_bounded_transcript(transcript, max_tokens=1000)
    assert "earlier transcript entries omitted" in prompt
    assert "entry 29" in prompt


@pytest.mark.asyncio
async def test_validation_prompt_interpolates_cluster_markers():
    from backend.agents.bioinformatics.validation import ValidationMixin

    class _Agent(ValidationMixin):
        pass

    prompt = _Agent()._build_validation_executor_prompt(
        {"tasks": []}, {"0": {"cell_type": "T cell"}},
        {"0": ["CD3D", "CD3E"]}, "liver", "mouse",
        {"var": "adata", "cluster_key": "leiden"}, "prior transcript",
    )
    assert "CD3D" in prompt and "CD3E" in prompt
    assert "Cluster markers (bounded metadata)" in prompt
    assert "Prior execution transcript (bounded)" in prompt
