"""Strict probe parser and deterministic fingerprint tests."""
import json

import pytest

from backend.services.working_memory.probe import (
    MARKER,
    ProbeOutcome,
    build_probe_code,
    fingerprint_from_object,
    parse_working_memory_probe,
)


def _object(name="adata", token="1", complete=True):
    return {
        "name": name,
        "kind": "anndata",
        "object_token": token,
        "shape": [10, 4],
        "complete": complete,
        "key_sets": {"obs": ["sample", "leiden"], "var": [], "obsm": ["X_pca"],
                     "obsp": [], "uns": ["log1p"], "layers": ["counts"]},
        "scale_class": "normalized_continuous",
        "raw_present": False,
        "log1p_present": True,
        "value_hashes": {"obs:sample": "a", "obs:leiden": "b"},
        "hash_complete": True,
        "design_views": [],
    }


def _payload(objects=None, complete=True):
    actual_objects = [_object()] if objects is None else objects
    return {
        "probe_version": 1,
        "ok": True,
        "complete": complete,
        "object_names": [item["name"] for item in actual_objects],
        "objects": actual_objects,
        "design_views": [],
        "omitted_object_count": 0,
        "truncated": not complete,
    }


def test_parser_rejects_malformed_and_accepts_empty_namespace():
    assert parse_working_memory_probe("noise\n") is None
    assert parse_working_memory_probe(MARKER + "{bad") is None
    assert parse_working_memory_probe(MARKER + json.dumps({"ok": True})) is None
    empty = _payload(objects=[])
    assert parse_working_memory_probe(MARKER + json.dumps(empty))["objects"] == []
    assert ProbeOutcome("ok", probe=empty).complete is True
    bad_omitted = _payload()
    bad_omitted["omitted_object_count"] = "x"
    assert parse_working_memory_probe(MARKER + json.dumps(bad_omitted)) is None
    bad_shape = _payload()
    bad_shape["objects"][0]["shape"] = ["x", 4]
    assert parse_working_memory_probe(MARKER + json.dumps(bad_shape)) is None


def test_parser_never_turns_malformed_marker_into_absence():
    assert parse_working_memory_probe(MARKER + '{"probe_version":1,"ok":true,') is None


def test_object_token_is_transient_not_in_fingerprint():
    first = fingerprint_from_object(_object(token="100"))
    second = fingerprint_from_object(_object(token="200"))
    assert "object_token" not in first
    assert first == second
    assert first["digest"] == second["digest"]


def test_fingerprint_is_value_hash_sensitive_and_stable():
    first = fingerprint_from_object(_object(token="1"))
    changed = _object(token="1")
    changed["value_hashes"] = {"obs:sample": "a", "obs:leiden": "different"}
    second = fingerprint_from_object(changed)
    assert first["digest"] != second["digest"]
    assert fingerprint_from_object(_object(token="x"))["digest"] == first["digest"]
    assert "id(" not in json.dumps(first)


def test_generated_probe_compiles_for_empty_spec():
    compile(build_probe_code({"design_maps": [], "cluster_columns": {}}), "<probe>", "exec")


def test_spec_carries_host_managed_names_from_sandbox():
    from backend.models.schemas import AnalysisState
    from backend.services.working_memory.lineage import (
        build_probe_spec, managed_names_for,
    )
    sandbox = type("S", (), {"host_managed_global_names": lambda self: ["_registry"]})()
    spec = build_probe_spec(AnalysisState(user_id="u"), managed_names=managed_names_for(sandbox))
    assert spec["managed_names"] == ["_registry"]
