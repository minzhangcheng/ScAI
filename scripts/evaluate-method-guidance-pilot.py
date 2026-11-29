#!/usr/bin/env python3
"""Generate frozen, opaque off/on plan pairs for the method-guidance pilot.

This development evaluator reads persisted JSONL planning requests, calls the
current configured Bioinformatics model, and writes only to a separate evidence
directory. It never loads, executes, or saves an AnalysisState.

Generation is resumable: stable inputs are bound into a versioned manifest,
each case is staged and atomically committed with two file digests, and the
public completion marker is published last.  Existing evidence that cannot be
proven to belong to the current identity is never overwritten.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any


_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from eval_manifest import (  # noqa: E402 - path bootstrap must run first
    CASE_COMPLETION_KIND,
    CASE_RECORD_KIND,
    CASE_STAGING_KIND,
    GENERATION_PRIVATE_KIND,
    GENERATION_PUBLIC_KIND,
    MANIFEST_VERSION,
    ManifestConflict,
    ManifestValidationError,
    atomic_write_bytes,
    atomic_write_json,
    canonical_json,
    case_lock,
    identity_sha256,
    make_manifest,
    payload_sha256,
    read_json,
    run_lock,
    safe_case_name,
    safe_endpoint,
    sha256_bytes,
    sha256_text,
    validate_case_record,
    validate_completion_marker,
    validate_manifest,
    validate_staging_record,
)


CASES = (
    ("case-01", "legacy", "7bc10a2b-b8f7-4c1a-ace8-cde783266f2e", 1351),
    ("case-02", "legacy", "7bc10a2b-b8f7-4c1a-ace8-cde783266f2e", 954),
    ("case-03", "legacy", "7bc10a2b-b8f7-4c1a-ace8-cde783266f2e", 622),
    ("case-04", "legacy", "7bc10a2b-b8f7-4c1a-ace8-cde783266f2e", 248),
    ("case-05", "legacy", "7bc10a2b-b8f7-4c1a-ace8-cde783266f2e", 100),
    ("case-06", "current", "e4306558-383e-49a3-a35f-d28ae38b1898", 259),
    ("case-07", "current", "e4306558-383e-49a3-a35f-d28ae38b1898", 104),
    ("case-08", "current", "0706bc07-fafa-49d9-aea1-5f58b869441d", 106),
    ("case-09", "current", "f219d62c-7f28-4368-a176-cb1a97a00bbe", 824),
    ("case-10", "current", "f219d62c-7f28-4368-a176-cb1a97a00bbe", 470),
)
ORDER_SEED = "method-guidance-b2-2026-08-31"
EVALUATION = "method-guidance-b2"
PROTOCOL_VERSION = 1
GENERATION_RETRY_TEMPLATE = (
    "\n\nIMPORTANT: Return valid JSON only. The top-level "
    "object must contain a non-empty steps array. Numeric IDs "
    "and depends_on entries must be numbers. Do not include "
    "analysis, commentary, or Markdown outside the JSON object. "
    "[retry:b2-{case_id}-{label}]"
)
GUIDANCE_HEADER = """

## Non-binding Method Decision Guidance
The retrieved guidance compares unranked approaches. Use observed facts to choose
and justify an executable method and its material parameters. Do not treat a
card as a required method or threshold. Put unresolved material alternatives
in key_decision_points for PI review.

{guidance}"""


def _sha256(text: str) -> str:
    """Compatibility wrapper for the shared canonical text digest."""
    return sha256_text(text)


def _write_json(path: Path, payload: Any) -> str:
    """Compatibility wrapper for the shared atomic JSON writer."""
    return atomic_write_json(path, payload)


def _arg(args: argparse.Namespace, name: str, default: Any) -> Any:
    return getattr(args, name, default)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _read_jsonl_line(path: Path, line_number: int) -> dict:
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, 1):
            if index == line_number:
                return json.loads(line)
    raise ValueError(f"{path} has no line {line_number}")


def _planning_prompt(row: dict) -> str:
    messages = row.get("messages") or []
    user_messages = [
        str(message.get("content") or "")
        for message in messages
        if message.get("role") == "user"
    ]
    if len(user_messages) != 1 or not user_messages[0].strip():
        raise ValueError("frozen call does not contain exactly one planning request")
    return user_messages[0]


def _insert_guidance(prompt: str, block: str) -> str:
    for anchor in ("\n## PI's Analysis Goals", "\n## Evidence Policy"):
        if anchor in prompt:
            return prompt.replace(anchor, block + anchor, 1)
    return prompt + block


def _prompt_section(prompt: str, heading: str) -> str:
    match = re.search(
        rf"(?ms)^{re.escape(heading)}\s*\n(.*?)(?=^## |\Z)",
        prompt,
    )
    return match.group(1).strip() if match else ""


def _focused_planning_query(prompt: str, build_query) -> str:
    """Recover the narrow production retrieval fields from a recorded prompt."""
    goals = _prompt_section(prompt, "## PI's Analysis Goals") or _prompt_section(
        prompt, "## PI's Analysis Goals (still binding on this revision)"
    )
    feedback = _prompt_section(prompt, "## PI's Feedback")
    affected_steps = _prompt_section(prompt, "## Steps To Revise")
    modality = ""
    if "\n## Data Context" in prompt:
        preamble = prompt.split("\n## Data Context", 1)[0].splitlines()[1:]
        modality = "\n".join(line for line in preamble if line.strip()).strip()
    return build_query(
        tasks=goals,
        modality=modality,
        feedback=feedback,
        affected_steps=affected_steps,
    )


def _build_guided_prompt(
    case_id: str,
    baseline_prompt: str,
    retrieval_query: str,
    hits: list[dict],
    guidance: str,
) -> str:
    """Fail if a frozen on/off pair would not contain a guidance contrast."""
    if not retrieval_query.strip():
        raise ValueError(f"{case_id}: empty retrieval query")
    if not hits:
        raise ValueError(f"{case_id}: retrieval returned no decision cards")
    if not guidance.strip():
        raise ValueError(f"{case_id}: retrieval returned empty guidance")
    guided_prompt = _insert_guidance(
        baseline_prompt,
        GUIDANCE_HEADER.format(guidance=guidance),
    )
    if guided_prompt == baseline_prompt:
        raise ValueError(f"{case_id}: guided prompt is identical to baseline")
    return guided_prompt


def _condition_order(case_id: str) -> list[str]:
    """Use the parity of the first raw digest byte, as the original flow did.

    ``sha256_bytes`` returns hexadecimal text, so the first *byte* must be
    recovered from the first two characters rather than looking at the first
    character (which is only a nibble) or the last character.
    """
    digest = sha256_bytes(f"{ORDER_SEED}:{case_id}".encode())
    first_byte = int(digest[:2], 16)
    return ["off", "on"] if first_byte % 2 == 0 else ["on", "off"]


def _generation_retry_prompt(case_id: str, label: str) -> str:
    return GENERATION_RETRY_TEMPLATE.format(case_id=case_id, label=label.lower())


def _load_config(database: Path, secret_file: Path, output_dir: Path):
    os.environ["SCAI_CONFIG_SECRET"] = secret_file.read_text(encoding="utf-8").strip()
    os.environ.setdefault("SCAI_DATA_DIR", str(output_dir))

    from backend.config._config import SystemConfig
    from backend.utils.secret_redaction import open_system_config_payload

    # Read the configured database in place and read-only.  Copying it into a
    # temporary snapshot previously risked touching a fixed-name file in the
    # evidence directory before run/evidence conflicts had been checked.
    database_uri = f"{Path(database).resolve().as_uri()}?mode=ro"
    connection = sqlite3.connect(database_uri, uri=True)
    try:
        row = connection.execute(
            "SELECT value FROM app_meta WHERE key=?",
            ("global_system_config",),
        ).fetchone()
    finally:
        connection.close()
    if not row:
        raise RuntimeError("global_system_config is unavailable")
    payload = open_system_config_payload(json.loads(row[0]))
    config = SystemConfig.model_validate(payload)
    config.api.require_key()
    return config


def _selected_cases(args: argparse.Namespace) -> tuple:
    limit = _arg(args, "case_limit", 0) or 0
    if not isinstance(limit, int) or limit < 0:
        raise ValueError("case_limit must be a non-negative integer")
    return CASES[:limit] if limit else CASES


def _prepare_cases(args: argparse.Namespace) -> list[dict]:
    """Re-read every selected source case and rebuild its actual prompts."""
    from backend.services.method_decision_cards import (
        build_planning_guidance_query,
        guidance_for_query,
        search_cards,
    )

    roots = {
        "current": Path(args.current_data),
        "legacy": Path(args.legacy_data),
    }
    prepared: list[dict] = []
    for case_id, store, session_id, line_number in _selected_cases(args):
        log_path = roots[store] / "sessions" / session_id / "logs" / "llm.jsonl"
        row = _read_jsonl_line(log_path, line_number)
        if row.get("agent") != "bioinformatics" or row.get("interaction_type") != "chat":
            raise ValueError(f"{case_id} is not a Bioinformatics chat call")
        baseline_prompt = _planning_prompt(row)
        retrieval_query = _focused_planning_query(
            baseline_prompt, build_planning_guidance_query
        )
        hits = [dict(card) for card in search_cards(retrieval_query)]
        guidance = guidance_for_query(retrieval_query)
        guided_prompt = _build_guided_prompt(
            case_id,
            baseline_prompt,
            retrieval_query,
            hits,
            guidance,
        )
        prompts = {"off": baseline_prompt, "on": guided_prompt}
        order = _condition_order(case_id)
        labels = {
            condition: label for condition, label in zip(order, ("A", "B"))
        }
        prepared.append(
            {
                "case_id": case_id,
                "store": store,
                "session_id": session_id,
                "line_number": line_number,
                "source_pointer": f"{session_id}/logs/llm.jsonl:{line_number}",
                "source_timestamp": row.get("timestamp"),
                "baseline_prompt": baseline_prompt,
                "retrieval_query": retrieval_query,
                "hits": hits,
                "retrieved_card_ids": [str(card["id"]) for card in hits],
                "guidance": guidance,
                "prompts": prompts,
                "order": order,
                "labels": labels,
            }
        )
    return prepared


def _sampling(args: argparse.Namespace, temperature: Any) -> dict:
    max_tokens = _arg(args, "max_tokens", None)
    if max_tokens is not None:
        max_tokens = int(max_tokens)
    return {
        "temperature": (
            float(temperature) if temperature is not None else None
        ),
        "max_tokens": max_tokens,
        "timeout": float(_arg(args, "timeout", 900.0)),
        "max_retries": 2,
    }


def _runtime_identity(args: argparse.Namespace, config, system_prompt: str) -> dict:
    if not isinstance(system_prompt, str) or not system_prompt.strip():
        raise ValueError("the Bioinformatics system prompt is empty")
    temperature = config.temperatures.bioinformatics
    return {
        "evaluation": EVALUATION,
        "protocol_version": PROTOCOL_VERSION,
        "source_commit": args.source_commit,
        "system_prompt_sha256": _sha256(system_prompt),
        "model": config.models.bioinformatics_model,
        "endpoint": safe_endpoint(config.api.llm_base_url),
        "sampling": _sampling(args, temperature),
        "retry_template_sha256": _sha256(GENERATION_RETRY_TEMPLATE),
    }


def _allocation_identity(prepared: dict) -> dict:
    return {
        "order": list(prepared["order"]),
        "labels": dict(prepared["labels"]),
        "order_seed_sha256": _sha256(ORDER_SEED),
        "rule": (
            "first byte of sha256(seed:case_id); even -> off,on; "
            "odd -> on,off"
        ),
    }


def _case_identity(prepared: dict, runtime: dict) -> dict:
    return {
        **runtime,
        "case_id": prepared["case_id"],
        "source_pointer": prepared["source_pointer"],
        "frozen_request_sha256": _sha256(prepared["baseline_prompt"]),
        "retrieval_query_sha256": _sha256(prepared["retrieval_query"]),
        "retrieved_card_ids": list(prepared["retrieved_card_ids"]),
        "guidance_sha256": _sha256(prepared["guidance"]),
        "guidance_chars": len(prepared["guidance"]),
        "condition_prompts_sha256": {
            condition: _sha256(prompt)
            for condition, prompt in prepared["prompts"].items()
        },
        "allocation": _allocation_identity(prepared),
    }


def _generation_identity(
    args: argparse.Namespace, runtime: dict, prepared_cases: list[dict]
) -> dict:
    case_selection = [
        {
            "case_id": prepared["case_id"],
            "store": prepared["store"],
            "session_id": prepared["session_id"],
            "line_number": prepared["line_number"],
            "source_pointer": prepared["source_pointer"],
            "frozen_request_sha256": _sha256(prepared["baseline_prompt"]),
        }
        for prepared in prepared_cases
    ]
    cases = [
        _case_identity(prepared, runtime) for prepared in prepared_cases
    ]
    return {
        **runtime,
        "case_selection": case_selection,
        "input_sha256": payload_sha256(
            {
                "case_selection": case_selection,
                "cases": cases,
            }
        ),
        "cases": cases,
    }


def _public_identity_from_private(private_identity: dict) -> dict:
    return {
        "evaluation": private_identity["evaluation"],
        "protocol_version": private_identity["protocol_version"],
        "source_commit": private_identity["source_commit"],
        "system_prompt_sha256": private_identity["system_prompt_sha256"],
        "model": private_identity["model"],
        "endpoint": private_identity["endpoint"],
        "sampling": private_identity["sampling"],
        "case_ids": [
            item["case_id"] for item in private_identity["case_selection"]
        ],
        "generation_identity_sha256": identity_sha256(private_identity),
    }


def _build_public_manifest(
    private_manifest: dict, created_at: str
) -> dict:
    private_identity = validate_manifest(
        private_manifest, kind=GENERATION_PRIVATE_KIND
    )
    return make_manifest(
        kind=GENERATION_PUBLIC_KIND,
        identity=_public_identity_from_private(private_identity),
        created_at=created_at,
        evaluation=EVALUATION,
        source_commit=private_identity["source_commit"],
        input_sha256=private_identity.get("input_sha256"),
        case_count=len(private_identity["case_selection"]),
        model=private_identity["model"],
        temperature=private_identity["sampling"]["temperature"],
        system_prompt_sha256=private_identity["system_prompt_sha256"],
        replay_mode=(
            "current system prompt plus exact persisted Bioinformatics "
            "planning request; guided condition inserts the current card block"
        ),
        retrieval_query=(
            "focused modality, PI goals, PI feedback, and affected-step "
            "sections using the production query builder"
        ),
    )


def _has_unproven_entries(output_dir: Path) -> bool:
    known_empty_dirs = {
        "pairs",
        "mapping",
        "completed",
        "blind-scores",
        ".staging",
    }
    for entry in output_dir.iterdir():
        if entry.name == ".locks":
            continue
        if entry.is_file() and entry.name.startswith("."):
            # A crashed atomic write may leave a hidden temporary file; it is
            # not a consumable result and is never overwritten.
            continue
        if entry.is_dir() and entry.name in known_empty_dirs:
            try:
                next(entry.iterdir())
            except StopIteration:
                continue
            return True
        return True
    return False


def _inspect_run(
    output_dir: Path, identity: dict, *, resume: bool
) -> dict:
    """Validate an existing run before any case is skipped or rewritten."""
    private_path = output_dir / "run.private.json"
    public_path = output_dir / "run.json"

    if not private_path.exists():
        if public_path.exists():
            payload = read_json(public_path, description="run manifest")
            if not isinstance(payload, dict) or (
                payload.get("manifest_version") != MANIFEST_VERSION
            ):
                raise ManifestConflict(
                    "existing run manifest has no supported identity proof "
                    "(legacy format); preserve it and start a new output directory"
                )
            raise ManifestConflict(
                "run manifest exists without its private identity manifest; "
                "preserve the existing run and start a new output directory"
            )
        if _has_unproven_entries(output_dir):
            raise ManifestConflict(
                "output directory contains unproven artifacts; preserve every "
                "existing byte and start a new output directory"
            )
        created_at = _now()
        private_manifest = make_manifest(
            kind=GENERATION_PRIVATE_KIND,
            identity=identity,
            created_at=created_at,
            evaluation=EVALUATION,
            source_commit=identity["source_commit"],
            cases={},
        )
        public_manifest = _build_public_manifest(
            private_manifest, created_at
        )
        # Publication is deferred until every selected case has been inspected
        # read-only.  A conflict in a later case must be found before any run
        # metadata or public manifest is written.
        return {
            "status": "new",
            "created_at": created_at,
            "private": private_manifest,
            "public": public_manifest,
            "write_private": True,
            "write_public": True,
        }

    private_manifest = read_json(
        private_path, description="private run manifest"
    )
    stored_identity = validate_manifest(
        private_manifest, kind=GENERATION_PRIVATE_KIND
    )
    if canonical_json(stored_identity) != canonical_json(identity):
        raise ManifestConflict(
            "generation identity conflict: model, endpoint, sampling, source "
            "version, case selection, frozen request, system prompt, condition "
            "prompt, guidance, or allocation rule differs from the existing "
            "run; preserve the existing run and start a new output directory"
        )
    created_at = private_manifest["created_at"]

    if public_path.exists():
        public_manifest = read_json(public_path, description="run manifest")
        public_identity = validate_manifest(
            public_manifest, kind=GENERATION_PUBLIC_KIND
        )
        expected_public = _public_identity_from_private(stored_identity)
        if canonical_json(public_identity) != canonical_json(expected_public):
            raise ManifestConflict(
                "public run manifest does not match the private generation "
                "identity; preserve the existing run"
            )
        expected_public_extras = {
            "evaluation": EVALUATION,
            "source_commit": stored_identity["source_commit"],
            "input_sha256": stored_identity.get("input_sha256"),
            "case_count": len(stored_identity["case_selection"]),
            "model": stored_identity["model"],
            "temperature": stored_identity["sampling"]["temperature"],
            "system_prompt_sha256": stored_identity["system_prompt_sha256"],
        }
        for key, expected in expected_public_extras.items():
            if public_manifest.get(key) != expected:
                raise ManifestConflict(
                    f"public run manifest field {key} does not match the "
                    "private generation identity; preserve the existing run"
                )
        write_public = False
    else:
        if not resume:
            raise ManifestConflict(
                "an existing run is present but incomplete; use --resume or "
                "start a new output directory"
            )
        public_manifest = _build_public_manifest(
            private_manifest, created_at
        )
        # As with a new run, hold the repaired public manifest until the whole
        # selected case set has been inspected read-only.
        write_public = True

    if not resume:
        raise ManifestConflict(
            "an existing run with identity proof is present; refusing to "
            "overwrite it. Use --resume or a new output directory"
        )
    return {
        "status": "existing",
        "created_at": created_at,
        "private": private_manifest,
        "public": public_manifest,
        "write_private": False,
        "write_public": write_public,
    }


def _case_paths(output_dir: Path, case_id: str) -> dict:
    name = safe_case_name(case_id)
    staging = output_dir / ".staging" / name
    return {
        "pair": output_dir / "pairs" / f"{name}.json",
        "mapping": output_dir / "mapping" / f"{name}.json",
        "marker": output_dir / "completed" / f"{name}.json",
        "staging": staging,
        "staging_pair": staging / "pair.json",
        "staging_mapping": staging / "mapping.json",
        "staging_record": staging / "case.json",
    }


def _validate_mapping_payload(mapping: Any, prepared: dict) -> dict:
    if not isinstance(mapping, dict):
        raise ManifestValidationError("condition mapping must be an object")
    if mapping.get("mapping_version") != MANIFEST_VERSION:
        raise ManifestConflict("condition mapping version is incompatible")
    if mapping.get("kind") != "method-guidance-condition-mapping":
        raise ManifestConflict("condition mapping has an unexpected kind")
    if mapping.get("case_id") != prepared["case_id"]:
        raise ManifestConflict("condition mapping case_id does not match")
    expected = {
        label: condition
        for condition, label in prepared["labels"].items()
    }
    if mapping.get("condition_by_label") != expected:
        raise ManifestConflict(
            "condition mapping does not match the recorded allocation rule"
        )
    return mapping


def _validate_pair_payload(
    pair: Any, prepared: dict, mapping: dict
) -> dict:
    if not isinstance(pair, dict):
        raise ManifestValidationError("pair must be an object")
    if pair.get("pair_version") != MANIFEST_VERSION:
        raise ManifestConflict("plan pair version is incompatible")
    if pair.get("kind") != "method-guidance-pair":
        raise ManifestConflict("plan pair has an unexpected kind")
    if pair.get("case_id") != prepared["case_id"]:
        raise ManifestConflict("plan pair case_id does not match")
    if pair.get("source_pointer") != prepared["source_pointer"]:
        raise ManifestConflict("plan pair source pointer does not match")
    if pair.get("store") != prepared["store"]:
        raise ManifestConflict("plan pair source store does not match")
    if pair.get("frozen_request_sha256") != _sha256(
        prepared["baseline_prompt"]
    ):
        raise ManifestConflict(
            "plan pair frozen request digest does not match the actual source"
        )
    if pair.get("retrieved_card_ids") != prepared["retrieved_card_ids"]:
        raise ManifestConflict("plan pair retrieved card ids do not match")
    if pair.get("guidance_chars") != len(prepared["guidance"]):
        raise ManifestConflict("plan pair guidance length does not match")

    outputs = pair.get("outputs")
    if not isinstance(outputs, dict) or set(outputs) != {"A", "B"}:
        raise ManifestConflict("plan pair must contain exactly blinded plans A and B")
    for label in ("A", "B"):
        output = outputs[label]
        if not isinstance(output, dict):
            raise ManifestValidationError(f"plan {label} must be an object")
        content = output.get("content")
        if not isinstance(content, str):
            raise ManifestValidationError(f"plan {label} content is missing")
        if output.get("content_sha256") != _sha256(content):
            raise ManifestConflict(
                f"plan {label} content digest does not match its text"
            )
        attempts = output.get("attempts")
        if not isinstance(attempts, list) or not attempts:
            raise ManifestConflict(f"plan {label} has no attempt records")
        for attempt in attempts:
            if not isinstance(attempt, dict):
                raise ManifestValidationError(
                    f"plan {label} attempt is not an object"
                )
            attempt_content = attempt.get("content")
            if not isinstance(attempt_content, str):
                raise ManifestValidationError(
                    f"plan {label} attempt content is missing"
                )
            if attempt.get("content_sha256") != _sha256(attempt_content):
                raise ManifestConflict(
                    f"plan {label} attempt content digest mismatch"
                )
    return pair


def _validate_request_evidence(
    evidence: Any, prepared: dict, pair: dict
) -> dict:
    """Check private evidence that each label saw its allocated condition."""
    if not isinstance(evidence, dict) or set(evidence) != {"A", "B"}:
        raise ManifestValidationError(
            "private request evidence must cover exactly A and B"
        )
    expected_conditions = {
        label: condition for condition, label in prepared["labels"].items()
    }
    for label in ("A", "B"):
        item = evidence[label]
        if not isinstance(item, dict):
            raise ManifestValidationError(
                f"private request evidence {label} is not an object"
            )
        condition = expected_conditions[label]
        base = prepared["prompts"][condition]
        base_sha = _sha256(base)
        retry_sha = _sha256(
            base + _generation_retry_prompt(prepared["case_id"], label)
        )
        if item.get("condition") != condition:
            raise ManifestConflict(
                f"{prepared['case_id']}: request evidence for {label} does not "
                "match the recorded allocation rule"
            )
        if item.get("prompt_sha256") != base_sha:
            raise ManifestConflict(
                f"{prepared['case_id']}: request evidence base prompt mismatch"
            )
        if item.get("retry_prompt_sha256") != retry_sha:
            raise ManifestConflict(
                f"{prepared['case_id']}: request evidence retry prompt mismatch"
            )
        private_attempts = item.get("attempts")
        public_attempts = pair["outputs"][label].get("attempts")
        if not isinstance(public_attempts, list):
            raise ManifestValidationError(
                f"{prepared['case_id']}: plan {label} attempts are invalid"
            )
        if not isinstance(private_attempts, list) or len(
            private_attempts
        ) != len(public_attempts):
            raise ManifestConflict(
                f"{prepared['case_id']}: request evidence attempt count mismatch"
            )
        for private_attempt, public_attempt in zip(
            private_attempts, public_attempts
        ):
            if not isinstance(private_attempt, dict):
                raise ManifestValidationError(
                    f"{prepared['case_id']}: private attempt is not an object"
                )
            if private_attempt.get("attempt") != public_attempt.get("attempt"):
                raise ManifestConflict(
                    f"{prepared['case_id']}: request evidence attempt order "
                    "mismatch"
                )
            if private_attempt.get("content_sha256") != public_attempt.get(
                "content_sha256"
            ):
                raise ManifestConflict(
                    f"{prepared['case_id']}: request evidence content mismatch"
                )
            if private_attempt.get("prompt_sha256") not in {
                base_sha,
                retry_sha,
            }:
                raise ManifestConflict(
                    f"{prepared['case_id']}: request evidence used an "
                    "unexpected prompt"
                )
    return evidence


def _load_staging_bundle(
    paths: dict, prepared: dict, expected_case_identity: dict
) -> dict:
    if not paths["staging"].is_dir():
        raise ManifestConflict("case staging directory is missing")
    if not all(
        paths[name].is_file()
        for name in ("staging_pair", "staging_mapping", "staging_record")
    ):
        raise ManifestConflict(
            f"{prepared['case_id']}: staging is incomplete or orphaned; "
            "preserve the files and start a new output directory"
        )
    pair_bytes = paths["staging_pair"].read_bytes()
    mapping_bytes = paths["staging_mapping"].read_bytes()
    staging_record = read_json(
        paths["staging_record"], description="staging record"
    )
    validate_staging_record(staging_record, case_id=prepared["case_id"])
    if canonical_json(staging_record["identity"]) != canonical_json(
        expected_case_identity
    ):
        raise ManifestConflict(
            f"{prepared['case_id']}: staged case identity conflicts with the "
            "current run identity"
        )
    if staging_record["pair_sha256"] != sha256_bytes(pair_bytes):
        raise ManifestConflict(
            f"{prepared['case_id']}: staged pair digest mismatch"
        )
    if staging_record["mapping_sha256"] != sha256_bytes(mapping_bytes):
        raise ManifestConflict(
            f"{prepared['case_id']}: staged mapping digest mismatch"
        )
    try:
        pair = json.loads(pair_bytes.decode("utf-8"))
        mapping = json.loads(mapping_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ManifestValidationError(
            f"{prepared['case_id']}: staged JSON is invalid: {exc}"
        ) from exc
    _validate_mapping_payload(mapping, prepared)
    _validate_pair_payload(pair, prepared, mapping)
    request_evidence = _validate_request_evidence(
        staging_record.get("request_evidence"), prepared, pair
    )
    return {
        "pair_bytes": pair_bytes,
        "mapping_bytes": mapping_bytes,
        "pair": pair,
        "mapping": mapping,
        "record": staging_record,
        "request_evidence": request_evidence,
        "pair_sha256": sha256_bytes(pair_bytes),
        "mapping_sha256": sha256_bytes(mapping_bytes),
        "outputs_sha256": _outputs_digest(pair),
    }


def _outputs_digest(pair: dict) -> dict:
    return {
        label: _sha256(pair["outputs"][label]["content"])
        for label in ("A", "B")
    }


def _validate_case_record_against(
    record: Any,
    prepared: dict,
    expected_case_identity: dict,
    *,
    pair_bytes: bytes,
    mapping_bytes: bytes,
    pair: dict,
) -> dict:
    validate_case_record(record, case_id=prepared["case_id"])
    if canonical_json(record["identity"]) != canonical_json(
        expected_case_identity
    ):
        raise ManifestConflict(
            f"{prepared['case_id']}: private case identity conflicts with the "
            "current run identity"
        )
    if record["pair_sha256"] != sha256_bytes(pair_bytes):
        raise ManifestConflict(
            f"{prepared['case_id']}: committed pair digest mismatch"
        )
    if record["mapping_sha256"] != sha256_bytes(mapping_bytes):
        raise ManifestConflict(
            f"{prepared['case_id']}: committed mapping digest mismatch"
        )
    if record.get("outputs_sha256") != _outputs_digest(pair):
        raise ManifestConflict(
            f"{prepared['case_id']}: committed output digests mismatch"
        )
    _validate_request_evidence(
        record.get("request_evidence"), prepared, pair
    )
    return record


def _case_record(
    prepared: dict,
    case_identity: dict,
    *,
    pair_bytes: bytes,
    mapping_bytes: bytes,
    pair: dict,
    request_evidence: dict,
    completed_at: str,
) -> dict:
    return {
        "manifest_version": MANIFEST_VERSION,
        "kind": CASE_RECORD_KIND,
        "created_at": completed_at,
        "case_id": prepared["case_id"],
        "identity": case_identity,
        "identity_sha256": identity_sha256(case_identity),
        "pair_sha256": sha256_bytes(pair_bytes),
        "mapping_sha256": sha256_bytes(mapping_bytes),
        "outputs_sha256": _outputs_digest(pair),
        "request_evidence": request_evidence,
    }


def _commit_bundle(
    output_dir: Path,
    private_path: Path,
    private_manifest: dict,
    prepared: dict,
    expected_case_identity: dict,
    generation_identity_sha256: str,
    bundle: dict,
    *,
    completed_at: str,
) -> None:
    """Publish pair, mapping, private record, then the public marker.

    Every existing byte is checked against the staged bundle before this
    function writes anything, so a conflicting pair, mapping, private record,
    or marker can never be partly overwritten.
    """
    paths = _case_paths(output_dir, prepared["case_id"])
    case_id = prepared["case_id"]

    for key, name in (
        ("pair", "pair_bytes"),
        ("mapping", "mapping_bytes"),
    ):
        target = paths[key]
        if target.exists() and target.read_bytes() != bundle[name]:
            raise ManifestConflict(
                f"{case_id}: existing {key} file conflicts with the staged "
                "material; preserve it and start a new output directory"
            )

    records = private_manifest.get("cases")
    if not isinstance(records, dict):
        raise ManifestConflict(
            f"{case_id}: private case records are structurally invalid; "
            "preserve the existing bytes and start a new output directory"
        )
    if case_id in records and not isinstance(records[case_id], dict):
        raise ManifestConflict(
            f"{case_id}: private case record is structurally invalid; "
            "preserve the existing bytes and start a new output directory"
        )
    existing_record = records.get(case_id)
    if existing_record is not None:
        _validate_case_record_against(
            existing_record,
            prepared,
            expected_case_identity,
            pair_bytes=bundle["pair_bytes"],
            mapping_bytes=bundle["mapping_bytes"],
            pair=bundle["pair"],
        )

    marker_path = paths["marker"]
    if marker_path.exists():
        marker = validate_completion_marker(
            read_json(marker_path, description="completion marker"),
            case_id=case_id,
        )
        if marker["generation_identity_sha256"] != generation_identity_sha256:
            raise ManifestConflict(
                f"{case_id}: existing completion marker belongs to a "
                "different generation run; preserve it and start a new output "
                "directory"
            )
        if (
            marker["pair_sha256"] != bundle["pair_sha256"]
            or marker["mapping_sha256"] != bundle["mapping_sha256"]
        ):
            raise ManifestConflict(
                f"{case_id}: existing completion marker conflicts with the "
                "staged material; preserve it and start a new output directory"
            )

    # All conflict checks passed; only now may existing evidence be created
    # or extended.
    for key, name in (
        ("pair", "pair_bytes"),
        ("mapping", "mapping_bytes"),
    ):
        target = paths[key]
        if not target.exists():
            atomic_write_bytes(target, bundle[name])

    record = _case_record(
        prepared,
        expected_case_identity,
        pair_bytes=bundle["pair_bytes"],
        mapping_bytes=bundle["mapping_bytes"],
        pair=bundle["pair"],
        request_evidence=bundle["request_evidence"],
        completed_at=completed_at,
    )
    if existing_record is None:
        private_manifest["cases"][case_id] = record
        atomic_write_json(private_path, private_manifest)

    marker_payload = {
        "manifest_version": MANIFEST_VERSION,
        "kind": CASE_COMPLETION_KIND,
        "case_id": case_id,
        "generation_identity_sha256": generation_identity_sha256,
        "pair_sha256": bundle["pair_sha256"],
        "mapping_sha256": bundle["mapping_sha256"],
        "completed_at": completed_at,
    }
    if not marker_path.exists():
        atomic_write_json(marker_path, marker_payload)


def _inspect_case(
    output_dir: Path,
    private_path: Path,
    private_manifest: dict,
    prepared: dict,
    expected_case_identity: dict,
    generation_identity_sha256: str,
) -> dict:
    """Classify one case without changing any existing byte."""
    paths = _case_paths(output_dir, prepared["case_id"])
    case_id = prepared["case_id"]
    records = private_manifest.get("cases")
    if not isinstance(records, dict):
        raise ManifestConflict(
            f"{case_id}: private case records are structurally invalid; "
            "preserve the existing bytes and start a new output directory"
        )
    if case_id in records and not isinstance(records[case_id], dict):
        raise ManifestConflict(
            f"{case_id}: private case record is structurally invalid; "
            "preserve the existing bytes and start a new output directory"
        )
    record = records.get(case_id)

    if paths["marker"].exists():
        marker = validate_completion_marker(
            read_json(paths["marker"], description="completion marker"),
            case_id=case_id,
        )
        if marker["generation_identity_sha256"] != generation_identity_sha256:
            raise ManifestConflict(
                f"{case_id}: completion marker belongs to a different "
                "generation run; preserve the existing bytes and start a new "
                "output directory"
            )
        if not paths["pair"].is_file() or not paths["mapping"].is_file():
            raise ManifestConflict(
                f"{case_id}: completion marker exists but a committed file is "
                "missing; preserve the run and start a new output directory"
            )
        pair_bytes = paths["pair"].read_bytes()
        mapping_bytes = paths["mapping"].read_bytes()
        if marker["pair_sha256"] != sha256_bytes(pair_bytes):
            raise ManifestConflict(
                f"{case_id}: committed pair no longer matches its completion "
                "marker; preserve the existing bytes"
            )
        if marker["mapping_sha256"] != sha256_bytes(mapping_bytes):
            raise ManifestConflict(
                f"{case_id}: committed mapping no longer matches its completion "
                "marker; preserve the existing bytes"
            )
        try:
            pair = json.loads(pair_bytes.decode("utf-8"))
            mapping = json.loads(mapping_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ManifestValidationError(
                f"{case_id}: committed JSON is invalid: {exc}"
            ) from exc
        _validate_mapping_payload(mapping, prepared)
        _validate_pair_payload(pair, prepared, mapping)
        if record is None:
            bundle = _load_staging_bundle(
                paths, prepared, expected_case_identity
            )
            if (
                bundle["pair_sha256"] != marker["pair_sha256"]
                or bundle["mapping_sha256"] != marker["mapping_sha256"]
            ):
                raise ManifestConflict(
                    f"{case_id}: completion marker and staging disagree; "
                    "preserve the existing bytes"
                )
            return {"status": "recover", "bundle": bundle}
        _validate_case_record_against(
            record,
            prepared,
            expected_case_identity,
            pair_bytes=pair_bytes,
            mapping_bytes=mapping_bytes,
            pair=pair,
        )
        return {"status": "complete"}

    if paths["staging"].is_dir() and any(paths["staging"].iterdir()):
        bundle = _load_staging_bundle(paths, prepared, expected_case_identity)
        if paths["pair"].exists() and paths["pair"].read_bytes() != bundle[
            "pair_bytes"
        ]:
            raise ManifestConflict(
                f"{case_id}: an existing pair conflicts with complete staging; "
                "preserve the files and start a new output directory"
            )
        if paths["mapping"].exists() and paths["mapping"].read_bytes() != bundle[
            "mapping_bytes"
        ]:
            raise ManifestConflict(
                f"{case_id}: an existing mapping conflicts with complete "
                "staging; preserve the files and start a new output directory"
            )
        if record is not None:
            _validate_case_record_against(
                record,
                prepared,
                expected_case_identity,
                pair_bytes=bundle["pair_bytes"],
                mapping_bytes=bundle["mapping_bytes"],
                pair=bundle["pair"],
            )
        return {"status": "recover", "bundle": bundle}

    if record is not None:
        if not paths["pair"].is_file() or not paths["mapping"].is_file():
            raise ManifestConflict(
                f"{case_id}: a private case record exists without both "
                "committed files; preserve the run and start a new output "
                "directory"
            )
        pair_bytes = paths["pair"].read_bytes()
        mapping_bytes = paths["mapping"].read_bytes()
        try:
            pair = json.loads(pair_bytes.decode("utf-8"))
            mapping = json.loads(mapping_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ManifestValidationError(
                f"{case_id}: committed JSON is invalid: {exc}"
            ) from exc
        _validate_mapping_payload(mapping, prepared)
        _validate_pair_payload(pair, prepared, mapping)
        _validate_case_record_against(
            record,
            prepared,
            expected_case_identity,
            pair_bytes=pair_bytes,
            mapping_bytes=mapping_bytes,
            pair=pair,
        )
        return {
            "status": "recover",
            "bundle": {
                "pair_bytes": pair_bytes,
                "mapping_bytes": mapping_bytes,
                "pair": pair,
                "mapping": mapping,
                "request_evidence": record["request_evidence"],
                "pair_sha256": sha256_bytes(pair_bytes),
                "mapping_sha256": sha256_bytes(mapping_bytes),
            },
        }

    if paths["pair"].exists() or paths["mapping"].exists():
        raise ManifestConflict(
            f"{case_id}: only an orphaned pair or mapping is present; preserve "
            "the existing bytes and start a new output directory"
        )
    return {"status": "new"}


def _build_pair_payload(prepared: dict, outputs: dict) -> dict:
    return {
        "pair_version": MANIFEST_VERSION,
        "kind": "method-guidance-pair",
        "case_id": prepared["case_id"],
        "store": prepared["store"],
        "source_pointer": prepared["source_pointer"],
        "source_timestamp": prepared["source_timestamp"],
        "frozen_request_sha256": _sha256(prepared["baseline_prompt"]),
        "retrieved_card_ids": list(prepared["retrieved_card_ids"]),
        "guidance_chars": len(prepared["guidance"]),
        "outputs": outputs,
    }


def _build_mapping_payload(prepared: dict) -> dict:
    return {
        "mapping_version": MANIFEST_VERSION,
        "kind": "method-guidance-condition-mapping",
        "case_id": prepared["case_id"],
        "condition_by_label": {
            label: condition
            for condition, label in prepared["labels"].items()
        },
    }


def _stage_case(
    output_dir: Path,
    prepared: dict,
    pair_payload: dict,
    mapping_payload: dict,
    case_identity: dict,
    request_evidence: dict,
    completed_at: str,
) -> dict:
    paths = _case_paths(output_dir, prepared["case_id"])
    staging = paths["staging"]
    if staging.exists() and any(staging.iterdir()):
        raise ManifestConflict(
            f"{prepared['case_id']}: unexpected staging material is already "
            "present; preserve it and start a new output directory"
        )
    pair = _validate_pair_payload(pair_payload, prepared, mapping_payload)
    _validate_mapping_payload(mapping_payload, prepared)
    _validate_request_evidence(request_evidence, prepared, pair)
    staging.mkdir(parents=True, exist_ok=True)
    pair_digest = atomic_write_json(paths["staging_pair"], pair_payload)
    mapping_digest = atomic_write_json(
        paths["staging_mapping"], mapping_payload
    )
    staging_record = make_manifest(
        kind=CASE_STAGING_KIND,
        identity=case_identity,
        created_at=completed_at,
        case_id=prepared["case_id"],
        pair_sha256=pair_digest,
        mapping_sha256=mapping_digest,
        outputs_sha256=_outputs_digest(pair),
        request_evidence=request_evidence,
    )
    atomic_write_json(paths["staging_record"], staging_record)
    pair_bytes = paths["staging_pair"].read_bytes()
    mapping_bytes = paths["staging_mapping"].read_bytes()
    return {
        "pair_bytes": pair_bytes,
        "mapping_bytes": mapping_bytes,
        "pair": pair,
        "mapping": mapping_payload,
        "record": staging_record,
        "request_evidence": request_evidence,
        "pair_sha256": sha256_bytes(pair_bytes),
        "mapping_sha256": sha256_bytes(mapping_bytes),
    }


async def _generate(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with run_lock(output_dir):
        config = _load_config(args.database, args.secret_file, output_dir)
        prepared_cases = _prepare_cases(args)
        system_prompt = config.prompts.bioinformatics_prompt
        model = config.models.bioinformatics_model
        temperature = config.temperatures.bioinformatics
        runtime = _runtime_identity(args, config, system_prompt)
        identity = _generation_identity(args, runtime, prepared_cases)
        run_state = _inspect_run(
            output_dir, identity, resume=bool(_arg(args, "resume", False))
        )
        private_path = output_dir / "run.private.json"
        private_manifest = run_state["private"]
        private_identity = validate_manifest(
            private_manifest, kind=GENERATION_PRIVATE_KIND
        )
        if not isinstance(private_manifest.get("cases"), dict):
            raise ManifestConflict(
                "private run case records are structurally invalid; preserve "
                "the existing bytes and start a new output directory"
            )
        generation_identity_sha256 = identity_sha256(private_identity)

        # Inspect the whole selected case set before creating or repairing any
        # case, and before publishing a deferred public manifest.  In
        # particular, a conflict in a later case must not be preceded by model
        # calls or writes for an earlier case.
        for prepared in prepared_cases:
            _inspect_case(
                output_dir,
                private_path,
                private_manifest,
                prepared,
                _case_identity(prepared, runtime),
                generation_identity_sha256,
            )

        if run_state.get("write_private"):
            atomic_write_json(private_path, private_manifest)
        if run_state.get("write_public"):
            atomic_write_json(output_dir / "run.json", run_state["public"])

        from backend.utils.formatting import safe_parse_json
        from backend.utils.llm_client import OpenAICompatibleClient

        client = None
        try:
            for prepared in prepared_cases:
                case_id = prepared["case_id"]
                expected_case_identity = _case_identity(prepared, runtime)
                with case_lock(output_dir, case_id):
                    state = _inspect_case(
                        output_dir,
                        private_path,
                        private_manifest,
                        prepared,
                        expected_case_identity,
                        generation_identity_sha256,
                    )
                    if state["status"] == "complete":
                        print(f"{case_id}: already complete", flush=True)
                        continue
                    if state["status"] == "recover":
                        _commit_bundle(
                            output_dir,
                            private_path,
                            private_manifest,
                            prepared,
                            expected_case_identity,
                            generation_identity_sha256,
                            state["bundle"],
                            completed_at=run_state["created_at"],
                        )
                        print(
                            f"{case_id}: recovered committed evidence",
                            flush=True,
                        )
                        continue

                    if client is None:
                        client = OpenAICompatibleClient(
                            api_key=config.api.api_key,
                            base_url=config.api.llm_base_url,
                            proxy_url=config.api.proxy_url,
                            session_id="method-guidance-b2",
                            agent_name="bioinformatics-evaluation",
                        )

                    outputs: dict[str, dict] = {}
                    request_evidence: dict[str, dict] = {}
                    for condition in prepared["order"]:
                        label = prepared["labels"][condition]
                        started = time.perf_counter()
                        request_prompt = prepared["prompts"][condition]
                        attempts = []
                        attempt_evidence = []
                        response = None
                        parsed = None
                        for attempt_number in (1, 2):
                            request_sha = _sha256(request_prompt)
                            response = await client.chat(
                                model=model,
                                messages=[
                                    {
                                        "role": "system",
                                        "content": system_prompt,
                                    },
                                    {
                                        "role": "user",
                                        "content": request_prompt,
                                    },
                                ],
                                temperature=temperature,
                                max_tokens=_arg(args, "max_tokens", None),
                                timeout=_arg(args, "timeout", 900.0),
                                max_retries=2,
                            )
                            parsed = safe_parse_json(
                                response.content, default=None
                            )
                            parseable = bool(
                                isinstance(parsed, dict)
                                and isinstance(parsed.get("steps"), list)
                                and parsed["steps"]
                            )
                            attempt_evidence.append(
                                {
                                    "attempt": attempt_number,
                                    "prompt_sha256": request_sha,
                                    "content_sha256": _sha256(
                                        response.content
                                    ),
                                    "usage": response.usage,
                                }
                            )
                            attempts.append(
                                {
                                    "attempt": attempt_number,
                                    "content": response.content,
                                    "content_sha256": _sha256(
                                        response.content
                                    ),
                                    "parseable_plan": parseable,
                                }
                            )
                            if parseable:
                                break
                            request_prompt = (
                                prepared["prompts"][condition]
                                + _generation_retry_prompt(case_id, label)
                            )
                        latency_ms = round(
                            (time.perf_counter() - started) * 1000
                        )
                        assert response is not None
                        outputs[label] = {
                            "content": response.content,
                            "content_sha256": _sha256(response.content),
                            "model": response.model,
                            "attempts": attempts,
                            "parseable_plan": bool(
                                isinstance(parsed, dict)
                                and isinstance(parsed.get("steps"), list)
                                and parsed["steps"]
                            ),
                            "step_count": len(parsed.get("steps", []))
                            if isinstance(parsed, dict)
                            else 0,
                        }
                        request_evidence[label] = {
                            "condition": condition,
                            "prompt_sha256": _sha256(
                                prepared["prompts"][condition]
                            ),
                            "retry_prompt_sha256": _sha256(
                                prepared["prompts"][condition]
                                + _generation_retry_prompt(case_id, label)
                            ),
                            "usage": response.usage,
                            "latency_ms": latency_ms,
                            "attempts": attempt_evidence,
                        }
                        print(
                            f"{case_id} {label}: complete in "
                            f"{latency_ms / 1000:.1f}s",
                            flush=True,
                        )

                    pair_payload = _build_pair_payload(prepared, outputs)
                    mapping_payload = _build_mapping_payload(prepared)
                    completed_at = _now()
                    bundle = _stage_case(
                        output_dir,
                        prepared,
                        pair_payload,
                        mapping_payload,
                        expected_case_identity,
                        request_evidence,
                        completed_at,
                    )
                    _commit_bundle(
                        output_dir,
                        private_path,
                        private_manifest,
                        prepared,
                        expected_case_identity,
                        generation_identity_sha256,
                        bundle,
                        completed_at=completed_at,
                    )
        finally:
            if client is not None:
                await client.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--current-data", type=Path, required=True)
    parser.add_argument("--legacy-data", type=Path, required=True)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--secret-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--case-limit", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--resume", action="store_true")
    asyncio.run(_generate(parser.parse_args()))


if __name__ == "__main__":
    main()
