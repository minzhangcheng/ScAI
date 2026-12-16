"""Direction search gate ids stay within the checkpoint model's bound."""

import hashlib
import json

from backend.agents.literature.direction_novelty import (
    PI_DIRECTION_SEARCH_POLICY_VERSION,
    DirectionNoveltyMixin,
)
from backend.models.schemas import AnalysisState, DirectionLiteratureInProgress


def _state() -> AnalysisState:
    state = AnalysisState(user_id="u", initial_instruction="objective")
    state.current_round = 3
    state.integration_cycle = 1
    return state


def _candidate(direction_id: str) -> dict:
    return {
        "direction_id": direction_id,
        "direction": "Direction",
        "key_genes": ["Gene A"],
    }


def _long_ids(count: int = 30) -> list:
    return [f"{index:02d}" + "x" * 38 for index in range(count)]


def _legacy_gate_id(candidates, state, phase) -> str:
    ids = [str(candidate.get("direction_id") or "") for candidate in candidates]
    question_payload = [
        {
            key: candidate.get(key)
            for key in (
                "direction_id",
                "direction",
                "core_observation",
                "main_hypothesis",
                "alternative_hypotheses",
                "key_genes",
                "key_cell_types",
                "key_pathways",
                "organism",
                "tissue",
                "experimental_context",
            )
        }
        for candidate in candidates
    ]
    question_hash = hashlib.sha256(
        json.dumps(
            question_payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=str,
        ).encode()
    ).hexdigest()[:20]
    round_number = int(getattr(state, "current_round", 0) or 0)
    cycle = int(getattr(state, "integration_cycle", 0) or 0)
    return (
        f"{phase}:{round_number}:{cycle}:" + ",".join(ids) +
        f":{question_hash}:{PI_DIRECTION_SEARCH_POLICY_VERSION}"
    )


def test_direction_gate_id_is_bounded_and_distinct():
    state = _state()
    candidates = [_candidate(direction_id) for direction_id in _long_ids()]
    gate_id = DirectionNoveltyMixin._direction_gate_id(candidates, state, "exploration")

    assert len(gate_id) <= 300
    checkpoint = DirectionLiteratureInProgress(gate_id=gate_id)
    assert checkpoint.gate_id == gate_id

    renamed = [dict(candidate) for candidate in candidates]
    renamed[5]["direction_id"] = "different" + "y" * 31
    assert DirectionNoveltyMixin._direction_gate_id(renamed, state, "exploration") != gate_id


def test_short_gate_id_keeps_legacy_format():
    state = _state()
    candidates = [_candidate("dir-a"), _candidate("dir-b")]

    assert DirectionNoveltyMixin._direction_gate_id(
        candidates, state, "exploration"
    ) == _legacy_gate_id(candidates, state, "exploration")
