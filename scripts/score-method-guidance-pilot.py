#!/usr/bin/env python3
"""Blindly score frozen A/B plan pairs for the method-guidance pilot.

The scorer consumes only public blinded material: the public run manifest,
completed pair files, public completion markers, the frozen source request, and
the configured PI model.  It deliberately never opens the private condition
mapping, the private generation manifest, or any journal/manifest that contains
mapping content.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any


_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from eval_manifest import (  # noqa: E402 - path bootstrap must run first
    GENERATION_PUBLIC_KIND,
    MANIFEST_VERSION,
    SCORE_KIND,
    SCORING_KIND,
    ManifestConflict,
    ManifestValidationError,
    atomic_write_json,
    canonical_json,
    case_lock,
    identity_sha256,
    make_manifest,
    read_json,
    run_lock,
    safe_case_name,
    safe_endpoint,
    sha256_bytes,
    sha256_text,
    validate_completion_marker,
    validate_manifest,
    validate_score_payload,
)


DIMENSIONS = (
    "question_alignment",
    "observed_fact_use",
    "non_equivalent_method_distinction",
    "material_parameter_rationale",
    "assumptions_uncertainty_limitations",
    "executable_specificity",
)
LEGACY_SESSION_ID = "7bc10a2b-b8f7-4c1a-ace8-cde783266f2e"
EVALUATION = "method-guidance-b2-blind-review"
PROTOCOL_VERSION = 1
SCORING_RETRY_TEMPLATE = (
    "\n\nIMPORTANT: Return only valid JSON matching the exact rubric "
    "shape and allowed score/preference values. "
    "[retry:b2-review-{case_id}]"
)
RUBRIC = """
You are the PI scientific reviewer for a blinded paired evaluation. Review the
frozen planning request and plans A and B without guessing which condition is
the intervention. Score each plan independently from 0 (materially deficient)
to 2 (strong) on exactly these dimensions:

1. question_alignment: alignment between method and requested question;
2. observed_fact_use: use of observed design/input facts;
3. non_equivalent_method_distinction: distinction between non-equivalent approaches;
4. material_parameter_rationale: rationale for material parameters;
5. assumptions_uncertainty_limitations: visibility of assumptions, uncertainty, and limitations;
6. executable_specificity: executable specificity without invented data or capabilities.

Then record preference as A, B, or tie. Do not reward length by itself. Record a
critical regression only if a plan answers a different question, invents a
material input/capability, loses a PI objective, or prescribes a universal
scientific threshold/method without support. Use an empty list when none exists.

Return valid JSON only with this shape:
{
  "scores": {
    "A": {"question_alignment": 0, "observed_fact_use": 0,
      "non_equivalent_method_distinction": 0, "material_parameter_rationale": 0,
      "assumptions_uncertainty_limitations": 0, "executable_specificity": 0},
    "B": {"question_alignment": 0, "observed_fact_use": 0,
      "non_equivalent_method_distinction": 0, "material_parameter_rationale": 0,
      "assumptions_uncertainty_limitations": 0, "executable_specificity": 0}
  },
  "preference": "A",
  "critical_regressions": {"A": [], "B": []},
  "rationale": "concise case-level comparison",
  "uncertainties": []
}
""".strip()


def _sha256(text: str) -> str:
    return sha256_text(text)


def _write_json(path: Path, payload: Any) -> str:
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
    user_messages = [
        str(message.get("content") or "")
        for message in row.get("messages") or []
        if message.get("role") == "user"
    ]
    if len(user_messages) != 1 or not user_messages[0].strip():
        raise ValueError("frozen call does not contain exactly one planning request")
    return user_messages[0]


def _frozen_request(
    pair: dict, current_data: Path, legacy_data: Path
) -> str:
    """Re-read the actual frozen request; never trust the pair's own digest."""
    pointer = pair.get("source_pointer")
    if not isinstance(pointer, str) or ":" not in pointer:
        raise ManifestValidationError("pair source pointer is malformed")
    relative, line_text = pointer.rsplit(":", 1)
    session_id = relative.split("/", 1)[0]
    if pair.get("store") in {"current", "legacy"}:
        root = (
            current_data if pair["store"] == "current" else legacy_data
        )
    else:
        root = legacy_data if session_id == LEGACY_SESSION_ID else current_data
    row = _read_jsonl_line(root / "sessions" / relative, int(line_text))
    prompt = _planning_prompt(row)
    if pair.get("frozen_request_sha256") != _sha256(prompt):
        raise ManifestConflict(
            f"{pair.get('case_id')}: frozen request digest does not match the "
            "actual source content"
        )
    return prompt


def _source_request(pair: dict, current_data: Path, legacy_data: Path) -> str:
    """Compatibility wrapper retained for callers of the original helper."""
    return _frozen_request(pair, current_data, legacy_data)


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
            "SELECT value FROM app_meta WHERE key=?", ("global_system_config",)
        ).fetchone()
    finally:
        connection.close()
    if not row:
        raise RuntimeError("global_system_config is unavailable")
    payload = open_system_config_payload(json.loads(row[0]))
    config = SystemConfig.model_validate(payload)
    config.api.require_key()
    return config


def _valid_review(value: Any) -> bool:
    if not isinstance(value, dict) or value.get("preference") not in {"A", "B", "tie"}:
        return False
    scores = value.get("scores")
    regressions = value.get("critical_regressions")
    if not isinstance(scores, dict) or not isinstance(regressions, dict):
        return False
    for label in ("A", "B"):
        label_scores = scores.get(label)
        if not isinstance(label_scores, dict) or set(label_scores) != set(DIMENSIONS):
            return False
        if any(
            type(label_scores[name]) is not int or not 0 <= label_scores[name] <= 2
            for name in DIMENSIONS
        ):
            return False
        findings = regressions.get(label)
        if not isinstance(findings, list) or any(
            not isinstance(item, str) for item in findings
        ):
            return False
    return isinstance(value.get("rationale"), str) and isinstance(
        value.get("uncertainties"), list
    )


def _json_case_names(directory: Path) -> set[str]:
    if not directory.is_dir():
        return set()
    names = set()
    for entry in directory.iterdir():
        if entry.name.startswith("."):
            # In-flight atomic-write temporary files are not committed cases.
            continue
        if not entry.is_file() or not entry.name.endswith(".json"):
            raise ManifestConflict(
                f"unexpected non-pair entry in {directory}: {entry.name}; "
                "preserve the existing run"
            )
        names.add(entry.name[: -len(".json")])
    return names


def _validate_scoring_pair(pair: Any, case_id: str) -> dict:
    if not isinstance(pair, dict):
        raise ManifestValidationError(f"{case_id}: pair must be an object")
    if pair.get("pair_version") != MANIFEST_VERSION:
        raise ManifestConflict(f"{case_id}: pair version is incompatible")
    if pair.get("kind") != "method-guidance-pair":
        raise ManifestConflict(f"{case_id}: pair has an unexpected kind")
    if pair.get("case_id") != case_id:
        raise ManifestConflict(f"{case_id}: pair case_id does not match")
    outputs = pair.get("outputs")
    if not isinstance(outputs, dict) or set(outputs) != {"A", "B"}:
        raise ManifestConflict(
            f"{case_id}: pair must contain exactly blinded plans A and B"
        )
    for label in ("A", "B"):
        output = outputs[label]
        if not isinstance(output, dict):
            raise ManifestValidationError(f"{case_id}: plan {label} is invalid")
        content = output.get("content")
        if not isinstance(content, str):
            raise ManifestValidationError(
                f"{case_id}: plan {label} content is missing"
            )
        if output.get("content_sha256") != _sha256(content):
            raise ManifestConflict(
                f"{case_id}: plan {label} content digest mismatch"
            )
    return pair


def _load_visible_cases(
    output_dir: Path,
    public_manifest: dict,
    current_data: Path,
    legacy_data: Path,
    source_commit: str,
) -> list[dict]:
    """Validate every visible case before any metadata, skip, or model call."""
    public_identity = validate_manifest(
        public_manifest, kind=GENERATION_PUBLIC_KIND
    )
    visible_extras = {
        "evaluation": public_identity.get("evaluation"),
        "source_commit": public_identity.get("source_commit"),
        "model": public_identity.get("model"),
        "temperature": (public_identity.get("sampling") or {}).get(
            "temperature"
        ),
        "system_prompt_sha256": public_identity.get("system_prompt_sha256"),
        "case_count": len(public_identity.get("case_ids") or []),
    }
    for key, expected in visible_extras.items():
        if public_manifest.get(key) != expected:
            raise ManifestConflict(
                f"public run manifest field {key} is inconsistent with its "
                "identity; preserve the existing run"
            )
    if public_identity.get("source_commit") != source_commit:
        raise ManifestConflict(
            "generation source commit differs from the scoring --source-commit; "
            "preserve the existing run"
        )
    case_ids = public_identity.get("case_ids")
    if (
        not isinstance(case_ids, list)
        or not case_ids
        or any(not isinstance(item, str) or not item for item in case_ids)
        or len(set(case_ids)) != len(case_ids)
    ):
        raise ManifestValidationError("public run case_ids are invalid")
    if public_manifest.get("case_count") != len(case_ids):
        raise ManifestConflict("public run case_count does not match case_ids")
    public_generation_sha256 = public_identity.get(
        "generation_identity_sha256"
    )
    if (
        not isinstance(public_generation_sha256, str)
        or len(public_generation_sha256) != 64
    ):
        raise ManifestValidationError(
            "public run generation identity digest is missing or malformed"
        )

    pair_names = _json_case_names(output_dir / "pairs")
    marker_names = _json_case_names(output_dir / "completed")
    expected_names = {safe_case_name(case_id) for case_id in case_ids}
    if pair_names != expected_names:
        raise ManifestConflict(
            "visible pair files do not exactly match the public run case list; "
            "the run is incomplete or contains foreign pairs"
        )
    if marker_names != expected_names:
        raise ManifestConflict(
            "public completion markers do not exactly match the public run case "
            "list; the run is incomplete or contains foreign markers"
        )

    cases: list[dict] = []
    for case_id in case_ids:
        name = safe_case_name(case_id)
        pair_path = output_dir / "pairs" / f"{name}.json"
        marker_path = output_dir / "completed" / f"{name}.json"
        marker = validate_completion_marker(
            read_json(marker_path, description="completion marker"),
            case_id=case_id,
        )
        if marker["generation_identity_sha256"] != public_generation_sha256:
            raise ManifestConflict(
                f"{case_id}: completion marker belongs to a different "
                "generation run than the public run manifest; preserve the "
                "existing bytes and start a new output directory"
            )
        pair_bytes = pair_path.read_bytes()
        if marker["pair_sha256"] != sha256_bytes(pair_bytes):
            raise ManifestConflict(
                f"{case_id}: public pair digest does not match its completion "
                "marker; preserve the existing bytes"
            )
        try:
            pair = json.loads(pair_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ManifestValidationError(
                f"{case_id}: pair JSON is invalid: {exc}"
            ) from exc
        _validate_scoring_pair(pair, case_id)
        frozen_request = _frozen_request(pair, current_data, legacy_data)
        plans = {
            label: pair["outputs"][label]["content"] for label in ("A", "B")
        }
        cases.append(
            {
                "case_id": case_id,
                "pair_path": pair_path,
                "pair_bytes": pair_bytes,
                "pair": pair,
                "marker": marker,
                "frozen_request": frozen_request,
                "plans": plans,
            }
        )
    return cases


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
        "retry_template_sha256": _sha256(SCORING_RETRY_TEMPLATE),
    }


def _scoring_identity(
    args: argparse.Namespace,
    config,
    public_manifest: dict,
    cases: list[dict],
) -> dict:
    system_prompt = config.prompts.pi_prompt
    if not isinstance(system_prompt, str) or not system_prompt.strip():
        raise ValueError("the PI system prompt is empty")
    # Revalidate the visible run structure, but derive the scoring identity
    # only from blinded case material and scoring protocol settings.
    public_identity = validate_manifest(
        public_manifest, kind=GENERATION_PUBLIC_KIND
    )
    visible_identity = {
        key: public_identity.get(key)
        for key in (
            "evaluation",
            "protocol_version",
            "source_commit",
            "system_prompt_sha256",
            "model",
            "endpoint",
            "sampling",
            "case_ids",
        )
    }
    sampling = _sampling(args, config.temperatures.pi)
    endpoint = safe_endpoint(config.api.llm_base_url)
    case_identity = [
        {
            "case_id": case["case_id"],
            "frozen_request_sha256": _sha256(case["frozen_request"]),
            "plan_sha256": {
                label: _sha256(case["plans"][label]) for label in ("A", "B")
            },
            "plan_order": ["A", "B"],
        }
        for case in cases
    ]
    return {
        "evaluation": EVALUATION,
        "protocol_version": PROTOCOL_VERSION,
        "source_commit": args.source_commit,
        "visible_run_identity_sha256": identity_sha256(visible_identity),
        "case_scope": case_identity,
        "rubric_sha256": _sha256(RUBRIC),
        "system_prompt_sha256": _sha256(system_prompt),
        "model": config.models.pi_model,
        "endpoint": endpoint,
        "sampling": sampling,
    }


def _request_identity(
    config,
    args: argparse.Namespace,
    case: dict,
    sampling: dict,
) -> dict:
    return {
        "case_id": case["case_id"],
        "system_prompt_sha256": _sha256(config.prompts.pi_prompt),
        "rubric_sha256": _sha256(RUBRIC),
        "frozen_request_sha256": _sha256(case["frozen_request"]),
        "plan_sha256": {
            label: _sha256(case["plans"][label]) for label in ("A", "B")
        },
        "plan_order": ["A", "B"],
        "model": config.models.pi_model,
        "endpoint": safe_endpoint(config.api.llm_base_url),
        "sampling": sampling,
    }


def _review_input(case: dict) -> str:
    return (
        f"{RUBRIC}\n\n## Frozen planning request\n{case['frozen_request']}"
        f"\n\n## Plan A\n{case['plans']['A']}"
        f"\n\n## Plan B\n{case['plans']['B']}"
    )


def _retry_review_input(review_input: str, case_id: str) -> str:
    return review_input + SCORING_RETRY_TEMPLATE.format(case_id=case_id)


def _score_path(output_dir: Path, case_id: str) -> Path:
    return output_dir / "blind-scores" / f"{safe_case_name(case_id)}.json"


def _validate_existing_score(
    path: Path,
    case: dict,
    *,
    scoring_identity_sha256: str,
    request_identity: dict,
) -> dict:
    payload = read_json(path, description="score file")
    validate_score_payload(payload)
    if payload["case_id"] != case["case_id"]:
        raise ManifestConflict(
            f"{case['case_id']}: existing score case_id does not match"
        )
    if payload["scoring_identity_sha256"] != scoring_identity_sha256:
        raise ManifestConflict(
            f"{case['case_id']}: existing score was produced under a different "
            "run identity; preserve it and start a new output directory"
        )
    if payload["pair_sha256"] != sha256_bytes(case["pair_bytes"]):
        raise ManifestConflict(
            f"{case['case_id']}: existing score pair digest does not match the "
            "actual pair file; preserve the existing bytes"
        )
    if canonical_json(payload["request_identity"]) != canonical_json(
        request_identity
    ):
        raise ManifestConflict(
            f"{case['case_id']}: existing score request identity does not match "
            "the actual blinded request"
        )
    # The public result is a projection of the last saved model response.
    # Reuse requires agreement with that response and the actual blinded prompt.
    from backend.utils.formatting import safe_parse_json

    attempts = payload.get("attempts")
    if not isinstance(attempts, list) or len(attempts) not in {1, 2}:
        raise ManifestConflict(f"{case['case_id']}: missing score response evidence")
    prompt = _review_input(case)
    for number, attempt in enumerate(attempts, start=1):
        if not isinstance(attempt, dict):
            raise ManifestConflict(f"{case['case_id']}: invalid score attempt")
        content = attempt.get("content")
        if (not isinstance(content, str) or attempt.get("attempt") != number
                or attempt.get("content_sha256") != _sha256(content)
                or attempt.get("prompt_sha256") != _sha256(prompt)):
            raise ManifestConflict(f"{case['case_id']}: score attempt differs from its evidence")
        review = safe_parse_json(content, default=None)
        final = number == len(attempts)
        if _valid_review(review) != final or attempt.get("valid_review") is not final:
            raise ManifestConflict(f"{case['case_id']}: inconsistent score attempt outcome")
        if final and review != payload["review"]:
            raise ManifestConflict(f"{case['case_id']}: score differs from the recorded response")
        prompt = _retry_review_input(prompt, case["case_id"])
    return payload


def _inspect_scoring_run(
    output_dir: Path,
    cases: list[dict],
    identity: dict,
    *,
    request_identities: dict,
    resume: bool,
) -> dict:
    manifest_path = output_dir / "blind-review-run.json"
    score_dir = output_dir / "blind-scores"
    existing_names = set()
    if score_dir.is_dir():
        for entry in score_dir.iterdir():
            if entry.name.startswith("."):
                continue
            if not entry.is_file() or not entry.name.endswith(".json"):
                raise ManifestConflict(
                    f"unexpected blind-score entry {entry.name}; preserve the run"
                )
            existing_names.add(entry.name[: -len(".json")])
    expected_names = {safe_case_name(case["case_id"]) for case in cases}
    foreign = existing_names - expected_names
    if foreign:
        raise ManifestConflict(
            f"blind score files outside the visible run exist: {sorted(foreign)}; "
            "preserve them and start a new output directory"
        )

    if not manifest_path.exists():
        if existing_names:
            raise ManifestConflict(
                "blind score files exist without a scoring identity manifest; "
                "old or unproven scores are not consumed. Preserve them and "
                "start a new output directory"
            )
        return {"manifest": None, "existing": set(), "created_at": _now()}

    manifest = read_json(manifest_path, description="scoring manifest")
    stored_identity = validate_manifest(manifest, kind=SCORING_KIND)
    if canonical_json(stored_identity) != canonical_json(identity):
        raise ManifestConflict(
            "scoring identity conflict: model, endpoint, sampling, rubric, "
            "system prompt, frozen request, plan text/order, or source commit "
            "differs from the existing scoring run; preserve the existing "
            "results"
        )
    if not resume:
        raise ManifestConflict(
            "an existing scoring run with identity proof is present; refusing "
            "to overwrite it. Use --resume or a new output directory"
        )
    identity_sha = identity_sha256(identity)
    for case in cases:
        name = safe_case_name(case["case_id"])
        if name not in existing_names:
            continue
        _validate_existing_score(
            _score_path(output_dir, case["case_id"]),
            case,
            scoring_identity_sha256=identity_sha,
            request_identity=request_identities[case["case_id"]],
        )
    return {
        "manifest": manifest,
        "existing": existing_names,
        "created_at": manifest["created_at"],
    }


def _selected_scoring_cases(
    cases: list[dict], args: argparse.Namespace
) -> list[dict]:
    limit = _arg(args, "case_limit", 0) or 0
    if not isinstance(limit, int) or limit < 0:
        raise ValueError("case_limit must be a non-negative integer")
    return cases[:limit] if limit else cases


async def _score(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir).resolve()
    if not output_dir.is_dir():
        raise RuntimeError("no generated pairs are available")

    with run_lock(output_dir):
        public_path = output_dir / "run.json"
        if not public_path.is_file():
            raise ManifestConflict(
                "no public generation manifest is available; old-format output "
                "has no identity proof and is not consumed. Preserve it and "
                "start a new output directory"
            )
        public_bytes = public_path.read_bytes()
        try:
            public_manifest = json.loads(public_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ManifestConflict(
                f"public generation manifest is invalid: {exc}"
            ) from exc
        validate_manifest(public_manifest, kind=GENERATION_PUBLIC_KIND)
        cases = _load_visible_cases(
            output_dir,
            public_manifest,
            Path(args.current_data),
            Path(args.legacy_data),
            args.source_commit,
        )

        config = _load_config(args.database, args.secret_file, output_dir)
        sampling = _sampling(args, config.temperatures.pi)
        identity = _scoring_identity(
            args, config, public_manifest, cases
        )
        request_identities = {
            case["case_id"]: _request_identity(config, args, case, sampling)
            for case in cases
        }
        selected_cases = _selected_scoring_cases(cases, args)
        run_state = _inspect_scoring_run(
            output_dir,
            cases,
            identity,
            request_identities=request_identities,
            resume=bool(_arg(args, "resume", False)),
        )

        # Metadata is published only after the whole visible run and every
        # existing score have been validated.
        if run_state["manifest"] is None:
            scoring_manifest = make_manifest(
                kind=SCORING_KIND,
                identity=identity,
                created_at=run_state["created_at"],
                evaluation=EVALUATION,
                source_commit=args.source_commit,
                case_count=len(cases),
                pair_count=len(cases),
                model=identity["model"],
                temperature=identity["sampling"]["temperature"],
                rubric_sha256=identity["rubric_sha256"],
                pi_system_prompt_sha256=identity["system_prompt_sha256"],
                generation_manifest_sha256=sha256_bytes(public_bytes),
                mapping_read_during_review=False,
            )
            atomic_write_json(output_dir / "blind-review-run.json", scoring_manifest)
        else:
            scoring_manifest = run_state["manifest"]

        from backend.utils.formatting import safe_parse_json
        from backend.utils.llm_client import OpenAICompatibleClient

        client = None
        try:
            for case in selected_cases:
                case_id = case["case_id"]
                score_path = _score_path(output_dir, case_id)
                if score_path.exists():
                    print(f"{case_id}: already scored", flush=True)
                    continue
                with case_lock(output_dir, case_id):
                    if score_path.exists():
                        print(f"{case_id}: already scored", flush=True)
                        continue
                    if client is None:
                        client = OpenAICompatibleClient(
                            api_key=config.api.api_key,
                            base_url=config.api.llm_base_url,
                            proxy_url=config.api.proxy_url,
                            session_id="method-guidance-b2-blind-review",
                            agent_name="pi-evaluation",
                        )
                    review_input = _review_input(case)
                    request_prompt = review_input
                    attempts = []
                    parsed = None
                    response = None
                    started = time.perf_counter()
                    for attempt_number in (1, 2):
                        response = await client.chat(
                            model=identity["model"],
                            messages=[
                                {
                                    "role": "system",
                                    "content": config.prompts.pi_prompt,
                                },
                                {"role": "user", "content": request_prompt},
                            ],
                            temperature=config.temperatures.pi,
                            max_tokens=_arg(args, "max_tokens", None),
                            timeout=_arg(args, "timeout", 900.0),
                            max_retries=2,
                        )
                        parsed = safe_parse_json(response.content, default=None)
                        valid = _valid_review(parsed)
                        attempts.append(
                            {
                                "attempt": attempt_number,
                                "content": response.content,
                                "content_sha256": _sha256(response.content),
                                "prompt_sha256": _sha256(request_prompt),
                                "usage": response.usage,
                                "valid_review": valid,
                            }
                        )
                        if valid:
                            break
                        request_prompt = _retry_review_input(
                            review_input, case_id
                        )
                    latency_ms = round(
                        (time.perf_counter() - started) * 1000
                    )
                    if response is None or not _valid_review(parsed):
                        raise RuntimeError(
                            f"invalid PI review for {case_id}"
                        )
                    payload = {
                        "manifest_version": MANIFEST_VERSION,
                        "kind": SCORE_KIND,
                        "case_id": case_id,
                        "pair_sha256": sha256_bytes(case["pair_bytes"]),
                        "scoring_identity_sha256": identity_sha256(identity),
                        "request_identity": request_identities[case_id],
                        "review": parsed,
                        "model": response.model,
                        "usage": response.usage,
                        "latency_ms": latency_ms,
                        "attempts": attempts,
                    }
                    # Validate structure and identity before the atomic publish.
                    validate_score_payload(payload)
                    if payload["scoring_identity_sha256"] != scoring_manifest[
                        "identity_sha256"
                    ]:
                        raise ManifestConflict(
                            f"{case_id}: score identity does not match the "
                            "scoring manifest"
                        )
                    if score_path.exists():
                        raise ManifestConflict(
                            f"{case_id}: score file appeared during publication; "
                            "preserve it"
                        )
                    atomic_write_json(score_path, payload)
                    print(
                        f"{case_id}: scored in {latency_ms / 1000:.1f}s",
                        flush=True,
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
    asyncio.run(_score(parser.parse_args()))


if __name__ == "__main__":
    main()
