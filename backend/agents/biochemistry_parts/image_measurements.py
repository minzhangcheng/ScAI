"""Turn measurements shown in a biochemistry image into indicator records.

Images were read into prose and stopped there. That prose routinely carries
every number a figure prints and the group label attached to each one, and none
of it reached ``state.biochemistry_indicators`` -- the structured sink that group
comparison, status classification and mechanism adjudication all read from. A
study whose biochemistry arrived as a figure therefore had, everywhere
downstream, no biochemistry at all: the values survived only as narrative quoted
from the vision text, while the gates correctly reported that nothing could be
adjudicated.

Kept out of the agent module, which is at its size limit.
"""
from __future__ import annotations

import hashlib
import logging
import math
import re
from typing import Any, Dict, List, Optional

from ...models.schemas import AnalysisState, DataFile
from ...utils.llm_client import UpstreamExhaustedError
from .prompts import image_measurement_extraction_prompt
from .records import clean_optional_text, reconcile_provenance

logger = logging.getLogger(__name__)

_MARKER = "measurement_extraction"
IMAGE_PREPROCESSING_VERSION = "white-background-v1"

# Every indicator ever minted is rendered into step 1's classification
# prompt, which does not truncate. How many rows one figure may contribute
# is therefore bounded here rather than left to whatever the model emits.
_MAX_ROWS_PER_IMAGE = 60

# A sample_number is a specimen identity, not a property of the picture. A
# figure showing a multi-group summary, a one-group mean/distribution, or an
# unstated observation unit cannot tell us which specimen any one bar came
# from, so those rows keep the source file, group label and notes but no
# sample number.
_SUMMARY_SAMPLE_NOTE = (
    "this figure reports several groups (a multi-group summary); a file-level "
    "sample number cannot identify one specimen per group, so no sample number "
    "was assigned"
)
_UNCLEAR_SAMPLE_NOTE = (
    "this reading's observation unit is not stated; no sample number was assigned"
)
_SINGLE_SAMPLE_REUSE_NOTE = (
    "single-sample image: reused the sample number declared at upload"
)
_SUMMARY_UNIT_NOTE = (
    "this reading is a summary (a mean/average or a distribution) rather than "
    "one specimen; its observation unit is not an individual sample, so no "
    "sample number was assigned"
)
_GROUP_LABEL_SAMPLE_NOTE = (
    "the figure's sample field repeats a group label instead of naming a "
    "specimen; no sample number was assigned"
)
_MULTI_INDIVIDUAL_SAMPLE_NOTE = (
    "this figure reports more than one reading, specimen or group; the "
    "upload's file-level sample number cannot be copied over the row's own "
    "specimen label, so that label is kept"
)
_UNIDENTIFIED_IN_NAMED_FIGURE_NOTE = (
    "this figure names other specimens, but this reading has no specimen "
    "label; the upload's file-level sample number was not copied, so no "
    "sample number was assigned"
)
_OBSERVATION_UNIT_UNKNOWN_NOTE = (
    "this reading's observation unit is explicitly unknown; no sample number "
    "was assigned"
)
# The extraction prompt asks for this explicit per-row classification. Missing
# or unrecognised values are treated as unknown, never as an individual.
_OBSERVATION_UNITS = frozenset({"individual", "summary", "unknown"})
# Values a model sometimes writes into "sample" for a summary statistic. They
# are not specimen identifiers and must not become a detected replicate count.
# SD/SEM/STD are not listed here: they also name specimens ("SD-1",
# "Mouse_SD3") and are separated from summary wording contextually below.
_NON_IDENTIFIER_SAMPLE_PREFIXES = (
    "n=", "n =", "mean", "average", "median",
)
# A one-group figure is not proof that the figure observes individuals: a bar
# or violin panel reports a summary, and the extraction's own wording says so
# through "mean", "median", "SEM", "error bars", "distribution", etc. Those
# rows must not inherit the upload's file-level sample number.
_SUMMARY_TEXT_PATTERN = re.compile(
    r"(?<![a-z])(?:means?|averages?|medians?|sem|s\.?e\.?m|std|stdev|s\.?d|"
    r"summar(?:y|ies)|distributions?|histograms?|box\s*plots?|whiskers?|"
    r"violins?|quantiles?|percentiles?|iqr|interquartile|bar\s*charts?|"
    r"error\s*bars?|standard\s+(?:deviation|error))"
    r"(?![a-z])|±|\+/-|(?<![a-z])n\s*=\s*\d|"
    r"均值|平均|中位数|标准差|标准误|误差|分布|箱线|小提琴|柱状|分位",
    re.IGNORECASE,
)
# A strain abbreviation followed by an individual index can be a specimen ID.
# Keep bare statistics and decimal values visible to the summary check.
_SPECIMEN_STAT_ABBREVIATION_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(?:stdev|sem|std|sd)(?:"
    r"[_-]\s*\d+"                               # SD-1, SEM_2
    r"|\d+"                                     # Mouse_SD3, SD3
    r"|\s+(?:rat|mouse|animal)\s*[._-]?\s*\d+"  # SD rat 3
    r")(?![A-Za-z0-9_]|[.,]\d)",                # not a larger token/decimal
    re.IGNORECASE,
)


def _summary_text_matches(text: str) -> bool:
    """Look for summary wording outside the specimen token, e.g. "SD-1 mean"."""
    masked = _SPECIMEN_STAT_ABBREVIATION_PATTERN.sub(" ", text)
    return bool(_SUMMARY_TEXT_PATTERN.search(masked))


def analysis_fingerprint(bio_file: DataFile, analysis: str) -> str:
    """Identify the image version these measurements were read from.

    Prefers the digest the vision step already computed; falls back to the text
    so the once-only guard still holds when the file could not be hashed.
    """
    extracted = bio_file.extracted_data or {}
    return str(extracted.get("input_sha256") or "") or hashlib.sha256(
        analysis.encode("utf-8", "replace")
    ).hexdigest()


def carry_marker_across_vision(bio_file: DataFile, marker: Optional[Dict[str, Any]]) -> None:
    """Put the once-only marker back after the vision step rewrote its home.

    ``_analyze_single_image`` owns ``extracted_data`` and replaces it wholesale
    on every non-terminal analysis, so an image the vision step grades anything
    other than usable is re-read each round -- and would have had its marker
    erased each round, re-minting the same measurements until they looked like
    replicates. The marker is keyed by image digest and preprocessing version,
    so restoring it cannot suppress extraction after either changes.
    """
    if marker is None or (bio_file.extracted_data or {}).get(_MARKER):
        return
    extracted = dict(bio_file.extracted_data or {})
    extracted[_MARKER] = marker
    bio_file.extracted_data = extracted


def already_minted(bio_file: DataFile, fingerprint: str) -> bool:
    extracted = bio_file.extracted_data or {}
    prior = extracted.get(_MARKER) or {}
    return (
        bool(fingerprint)
        and prior.get("input_sha256") == fingerprint
        and prior.get("preprocessing_version") == extracted.get("preprocessing_version")
    )


def mark_minted(bio_file: DataFile, fingerprint: str, indicator_ids: List[str]) -> None:
    """Record what this image version produced.

    ``process`` runs once per round. Without this, one figure's measurements
    would be appended again every round, and the duplicates would read
    downstream as replicates the experiment never had.
    """
    extracted = dict(bio_file.extracted_data or {})
    extracted[_MARKER] = {
        "input_sha256": fingerprint,
        "preprocessing_version": extracted.get("preprocessing_version"),
        "indicator_ids": list(indicator_ids),
        "count": len(indicator_ids),
    }
    bio_file.extracted_data = extracted


def provenance_notes(filename: str, row: Dict[str, Any],
                     extraction_notes: Optional[str] = None) -> List[str]:
    """Say where the number came from and how firmly the figure states it.

    A value estimated against an axis and a value printed as text are not the
    same evidence. The significance marker beside a panel is the test the authors
    actually ran; deriving one from two extracted group means would invent a
    statistic, so it is carried across verbatim instead.
    """
    panel = clean_optional_text(row.get("panel"))
    origin = f"value read from image {filename}"
    if panel:
        origin += f", panel {panel}"
    notes = [origin]
    if str(row.get("readout") or "").strip().lower() == "chart_estimate":
        notes.append("chart estimate read against an axis, not a printed number")
    description = clean_optional_text(row.get("value_description"))
    if description:
        notes.append(f"source value description: {description}")
    if extraction_notes:
        notes.append(f"image extraction limitations: {extraction_notes}")
    annotation = clean_optional_text(row.get("statistical_annotation"))
    if annotation:
        notes.append(f"figure annotates {annotation}")
    # Always kept as prose as well. Whether it may also become a
    # BiochemistryIndicator.sample_number depends on whether the figure is
    # showing individuals or a summary -- see register_rows/_sample_decision.
    replicate = clean_optional_text(row.get("sample"))
    if replicate:
        notes.append(f"figure labels this reading {replicate!r}")
    observation_unit = _observation_unit(row.get("observation_unit"))
    if observation_unit:
        notes.append(f"figure reports the observation unit as {observation_unit}")
    return notes


def extraction_is_readable(payload: Any) -> bool:
    """Whether the extraction response can be read at all.

    A readable answer carries ``results`` as a list; an EMPTY one is a real
    answer about a qualitative panel, and the image is finished with. Anything
    else means the response could not be read, and the two must not be
    conflated: the once-only marker is permanent, so recording "nothing to
    mint" for a response that was merely unparseable silences that image for
    the rest of the session, including after the operator switches models.

    The unreadable case is not hypothetical. ``_safe_parse_json`` returns the
    FIRST balanced object it finds, so a model that answers with a bare JSON
    array — observed behaviour on at least one configured vision model — yields
    a single measurement row carrying no ``results`` key at all.
    """
    return isinstance(payload, dict) and isinstance(payload.get("results"), list)


def usable_rows(payload: Any) -> List[Dict[str, Any]]:
    """Keep the rows that carry a name and a real number, bounded."""
    rows = payload.get("results") if isinstance(payload, dict) else None
    kept: List[Dict[str, Any]] = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        indicator = clean_optional_text(row.get("indicator"))
        if not indicator:
            continue
        try:
            value = float(row.get("value"))
        except (TypeError, ValueError):
            logger.warning(
                "[BiochemistryImage] non-numeric value for %r: %r",
                indicator, row.get("value"),
            )
            continue
        if not math.isfinite(value):
            logger.warning("[BiochemistryImage] non-finite value for %r", indicator)
            continue
        kept.append({**row, "indicator": indicator, "value": value})
        if len(kept) >= _MAX_ROWS_PER_IMAGE:
            logger.warning(
                "[BiochemistryImage] capping this image at %d measurement(s)",
                _MAX_ROWS_PER_IMAGE,
            )
            break
    return kept


def _explicit_sample_identifier(value: Any) -> Optional[str]:
    """Return a per-specimen label, not a summary-statistic token.

    The extraction prompt calls this field ``sample``. A figure that labels an
    individual observation "DKO_3" is naming a specimen; a bar chart that
    labels a mean "n=3" is not. Keeping the second kind out of sample_number is
    what stops one group summary from reading downstream as one replicate.
    """
    text = clean_optional_text(value)
    if text is None:
        return None
    # Summary wording is not a specimen identifier even when it appears in the
    # sample field (for example "mean", "n=3", "distribution" or "box plot").
    # A specimen-style "SD-1"/"Mouse_SD3" is masked first so it is not read as
    # the "SD" statistic, while any other summary wording still counts.
    if _summary_text_matches(text):
        return None
    lowered = text.casefold().replace(" ", "")
    if "±" in text or lowered.startswith(
        tuple(prefix.replace(" ", "") for prefix in _NON_IDENTIFIER_SAMPLE_PREFIXES)
    ):
        return None
    return text


def _figure_group_labels(rows: List[Dict[str, Any]]) -> List[str]:
    """Distinct group labels the figure prints, in first-seen order."""
    labels: List[str] = []
    seen = set()
    for row in rows:
        label = clean_optional_text(row.get("group"))
        if label is None:
            continue
        key = label.casefold()
        if key not in seen:
            seen.add(key)
            labels.append(label)
    return labels


def _observation_unit(value: Any) -> Optional[str]:
    """Normalize the prompt's explicit individual/summary/unknown field.

    Missing or unrecognised wording is not an individual declaration. The
    caller must fall back to conservative handling, so an old payload that
    predates the field cannot silently turn a mean into a specimen.
    """
    text = clean_optional_text(value)
    if text is None:
        return None
    key = re.sub(r"[\s\-]+", "_", text.casefold())
    return key if key in _OBSERVATION_UNITS else None


def _summary_evidence(row: Dict[str, Any], observation_unit: Optional[str]) -> bool:
    """Whether anything in the row says the number summarises observations."""
    raw_sample = clean_optional_text(row.get("sample"))
    # Only a label that survives the specimen checks may exempt its own
    # repetition in value_description; "SD 0.5" and "mean ± SD" never do.
    verified_sample = _explicit_sample_identifier(raw_sample)
    return bool(
        observation_unit == "summary"
        or (raw_sample is not None and _summary_text_matches(raw_sample))
        or _describes_summary(row.get("value_description"), verified_sample)
    )


def _figure_individual_labels(
    rows: List[Dict[str, Any]], figure_group_labels: List[str]
) -> List[str]:
    """Distinct per-specimen labels the figure actually names.

    A group label written into the sample field is not a specimen identity, and
    a row whose own evidence says mean/median/error bars is not an individual.
    These are the labels that would be destroyed if one file-level sample number
    were copied over every row.
    """
    group_keys = {label.casefold() for label in figure_group_labels}
    labels: List[str] = []
    seen = set()
    for row in rows:
        observation_unit = _observation_unit(row.get("observation_unit"))
        if _summary_evidence(row, observation_unit):
            continue
        label = _explicit_sample_identifier(row.get("sample"))
        if label is None:
            continue
        key = label.casefold()
        if key in group_keys or key in seen:
            continue
        seen.add(key)
        labels.append(label)
    return labels


def _describes_summary(value: Any, specimen_label: Optional[str] = None) -> bool:
    """Whether free text says this reading summarises more than one observation.

    ``value_description`` carries the source wording for means, error bars and
    distributions. Such a row is not an observation of one named specimen, so
    a file-level upload number must not become a replicate.

    When this row has a verified specimen label, only an exact occurrence of
    that label is exempted before the summary pattern runs: a description that
    merely repeats "SD-1" does not turn that specimen into a summary.  A
    different label, a bare "SD", a statistical number ("SD 0.5") or
    "standard error (SEM 3)" stays visible and still withholds the row.
    """
    text = clean_optional_text(value)
    if not text:
        return False
    if specimen_label and _SPECIMEN_STAT_ABBREVIATION_PATTERN.search(specimen_label):
        own_label = re.compile(
            r"(?<![A-Za-z0-9_])"
            + re.escape(specimen_label)
            + r"(?![A-Za-z0-9_]|[.,]\d)",
            re.IGNORECASE,
        )
        text = own_label.sub(" ", text)
    return bool(_SUMMARY_TEXT_PATTERN.search(text))


def _sample_decision(
    row: Dict[str, Any],
    *,
    file_sample_number: Optional[int],
    figure_group_labels: List[str],
    figure_individual_labels: Optional[List[str]] = None,
    figure_row_count: int = 1,
) -> tuple[Optional[int], Optional[str], Optional[str]]:
    """Decide what one image row may contribute to specimen identity.

    Returns ``(file_sample_number, row_sample_value, note)`` for
    ``reconcile_provenance``. The declared/parsed precedence itself stays in
    that shared function; this only decides whether the figure is observing
    individuals at all.

    The extraction prompt asks each row for an explicit ``observation_unit``
    (individual / summary / unknown). A missing or unrecognised value is
    treated as unknown, never as an individual: a one-group bar chart can be a
    single mean, and nothing in "one group" proves one specimen.

    * a row that explicitly names a specimen is a per-sample observation, and
      keeps that label;
    * when the figure names more than one specimen, or plots more than one
      group, the upload's single file-level number is never copied over those
      rows -- otherwise distinct specimens collapse to one replicate;
    * a multi-group figure is a summary view without named individuals -- the
      file number belongs to the upload, not to each group's specimen;
    * a row with no label in a labelled figure has an unclear unit and is
      withheld, as is any unlabelled row in a figure that names specimens;
    * summary evidence (the explicit unit, ``sample`` wording, or
      ``value_description`` other than an exact repetition of the row's own
      verified specimen label) always withholds the number;
    * only an explicitly individual reading in a genuinely single-sample image
      may reuse its uploaded number.
    """
    individual_labels = list(figure_individual_labels or [])
    observation_unit = _observation_unit(row.get("observation_unit"))
    summary_evidence = _summary_evidence(row, observation_unit)

    explicit_sample = _explicit_sample_identifier(row.get("sample"))
    if explicit_sample is not None and not summary_evidence:
        if any(
            explicit_sample.casefold() == label.casefold()
            for label in figure_group_labels
        ):
            return None, None, _GROUP_LABEL_SAMPLE_NOTE
        # The row already names a specimen. Keep it rather than replacing it
        # with a file-level number whenever the figure compares groups, names
        # more than one individual, or reports several readings that may
        # belong to different specimens. A single-row figure keeps the
        # existing declared-wins rule.
        if (
            len(figure_group_labels) >= 2
            or len(individual_labels) > 1
            or (individual_labels and figure_row_count > 1)
        ):
            return None, explicit_sample, _MULTI_INDIVIDUAL_SAMPLE_NOTE
        return file_sample_number, explicit_sample, None

    label = clean_optional_text(row.get("group"))
    if len(figure_group_labels) >= 2:
        note = _SUMMARY_SAMPLE_NOTE if label is not None else _UNCLEAR_SAMPLE_NOTE
        return None, None, note
    if figure_group_labels and label is None:
        return None, None, _UNCLEAR_SAMPLE_NOTE
    if summary_evidence:
        return None, None, _SUMMARY_UNIT_NOTE
    if individual_labels:
        # This figure names individuals, but this row does not say which one.
        return None, None, _UNIDENTIFIED_IN_NAMED_FIGURE_NOTE
    if observation_unit == "individual" and figure_row_count > 1:
        return None, None, (
            "Multiple individual readings are shown without specimen labels. "
            "The upload number cannot identify which readings share a specimen."
        )
    if observation_unit == "individual" and file_sample_number is not None:
        return file_sample_number, None, _SINGLE_SAMPLE_REUSE_NOTE
    if observation_unit == "unknown":
        return None, None, _OBSERVATION_UNIT_UNKNOWN_NOTE
    return None, None, _UNCLEAR_SAMPLE_NOTE


async def register_rows(agent, bio_file: DataFile, rows: List[Dict[str, Any]],
                        state: AnalysisState, extraction_notes: Optional[str] = None) -> List[str]:
    """Send each row through the same reconcile/add path a data file uses.

    ``reconcile_provenance`` already accepts a group label parsed from a file
    body when the upload declared none, and records that it did so. That is
    exactly the image case: the label can only live inside the picture — and
    for an image it is authoritative, because one figure carries every group it
    plots and so can be uploaded under only one of them. Left to the ordinary
    declared-wins rule, a Control-vs-treated chart uploaded under either arm
    mints both arms' bars under that one group and the comparison runs against
    itself.

    Replicate identity follows the figure's observation unit, not the upload
    number. ``biochemistry_sample_counts`` derives a group's detected n from
    the distinct ``sample_number`` values on its indicators and treats it as
    authoritative over the declared design. A file-level number copied onto
    every bar of a two-group means chart would therefore restate both groups as
    n=1. So: an explicit per-specimen label is passed through the shared
    declared/parsed rules and is never overwritten when the figure compares
    groups or names several individuals; a multi-group summary, a one-group
    summary (the prompt's explicit ``observation_unit``, or wording saying
    mean/median/error bars), an unknown unit, or an unlabelled row in a figure
    that names specimens is minted without a sample number and says why in
    ``provenance_notes``; and only an explicitly individual reading in a
    genuinely single-sample image reuses an uploaded number.

    All or nothing: ``add_result`` commits to ``state`` as it goes, so a row
    that raises part way would leave the earlier rows behind with no once-only
    marker, and the next round would mint the whole figure again on top of them
    — duplicates that read downstream as replicates the experiment never had.
    """
    start = len(state.biochemistry_indicators)
    minted: List[str] = []
    figure_group_labels = _figure_group_labels(rows)
    figure_individual_labels = _figure_individual_labels(
        rows, figure_group_labels
    )
    try:
        for row in rows:
            file_sample, row_sample, sample_note = _sample_decision(
                row,
                file_sample_number=bio_file.sample_number,
                figure_group_labels=figure_group_labels,
                figure_individual_labels=figure_individual_labels,
                figure_row_count=len(rows),
            )
            group_id, sample_number, label, notes = reconcile_provenance(
                file_group_id=bio_file.group_id,
                file_sample_number=file_sample,
                row_group_label=row.get("group"),
                row_sample_value=row_sample,
                state=state,
                row_label_is_authoritative=True,
            )
            if sample_note:
                notes.append(sample_note)
            record = await agent.add_result(
                indicator=row["indicator"],
                value=row["value"],
                unit=clean_optional_text(row.get("unit")) or "",
                state=state,
                reference_range=clean_optional_text(row.get("reference_range")),
                group_id=group_id,
                sample_number=sample_number,
                source_group_label=label,
                provenance_notes=provenance_notes(bio_file.filename, row, extraction_notes) + notes,
            )
            minted.append(record.id)
    except BaseException:
        del state.biochemistry_indicators[start:]
        raise
    return minted


async def extract_image_measurements(agent, state: AnalysisState,
                                     image_files: List[DataFile],
                                     instruction: str) -> Dict[str, Optional[str]]:
    """Mint indicator records from the measurements each image prints.

    Returns ``{file_path: analysis-or-None}`` so the image step that follows
    reuses this vision pass rather than paying for it twice.
    """
    analyses: Dict[str, Optional[str]] = {}
    for bio_file in image_files:
        prior_marker = (bio_file.extracted_data or {}).get(_MARKER)
        try:
            analysis = await agent._analyze_single_image(bio_file, instruction)
        finally:
            # The vision step also replaces ``extracted_data`` on the path where
            # it RAISES: an exhausted upstream writes {"error": ...} and re-raises
            # so the workflow's LLM-failure gate can offer Retry, and that retry
            # re-enters this node. Restoring the marker unconditionally is what
            # stops the retry from minting the same figure a second time.
            carry_marker_across_vision(bio_file, prior_marker)
        analyses[bio_file.file_path] = analysis
        if not analysis:
            continue

        fingerprint = analysis_fingerprint(bio_file, analysis)
        if already_minted(bio_file, fingerprint):
            logger.info(
                "[BiochemistryImage] measurements already registered for %s",
                bio_file.filename,
            )
            continue

        try:
            response = await agent.chat(
                image_measurement_extraction_prompt(bio_file.filename, analysis),
                temperature=0.1,
            )
            payload = agent._safe_parse_json(
                response, agent_label="BiochemistryAgent"
            )
            if not extraction_is_readable(payload):
                logger.warning(
                    "[BiochemistryImage] unreadable extraction response for %s; "
                    "leaving the image unmarked so a later round can retry",
                    bio_file.filename,
                )
                continue
            rows = usable_rows(payload)
            minted = await register_rows(
                agent, bio_file, rows, state,
                extraction_notes=clean_optional_text(payload.get("notes")),
            )
            if prior_marker and prior_marker.get("input_sha256") == fingerprint:
                # Replace only this unchanged image's previous generation, and
                # only after successful extraction/registration. Manual entries
                # and other images are not identified by these stored IDs.
                previous_ids = set(prior_marker.get("indicator_ids") or [])
                state.biochemistry_indicators[:] = [
                    record for record in state.biochemistry_indicators
                    if record.id not in previous_ids
                ]
        except UpstreamExhaustedError:
            raise
        except Exception:
            logger.exception(
                "[BiochemistryImage] failed to extract measurements from %s",
                bio_file.filename,
            )
            continue

        mark_minted(bio_file, fingerprint, minted)
        logger.info(
            "[BiochemistryImage] registered %d measurement(s) from %s",
            len(minted), bio_file.filename,
        )
    return analyses
