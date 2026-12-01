"""Round synthesis, cross-modal synthesis, and the final summary.

Moved verbatim out of backend/agents/pi_agent.py; composed into PIAgent.
"""
from typing import Dict, Any, List, Optional
import asyncio
import json
import logging
import re

from ...utils.mechanism_policy import MECHANISM_EVIDENCE_POLICY
from ...utils.bioinformatics_evidence import EVIDENCE_REVIEW_GUIDANCE, render_evidence_briefs
from ...utils.formatting import loads_llm_json
from ...utils.llm_client import UpstreamExhaustedError
from ...services.report.round_chapters import (
    assemble_round_chapter, chapter_prompt, round_artifact_catalog,
)
from ..prompt_blocks import build_integration_block
from ...utils.direction_payload import (
    build_direction_projection_block,
    collect_direction_projections,
)

# Configure logger
logger = logging.getLogger(__name__)
from ...models.schemas import (
    AnalysisPhase,
    AnalysisState,
    RoundResult,
    CrossModalSynthesis,
    CrossModalMechanismCandidate,
)

from .shared import (  # noqa: F401
    _CONTROL_SIGNAL_RESULTS,
    _BRIEF_PREFERRED_TYPES,
    _BRIEF_QC_MARKERS,
    _DIRECTION_CANDIDATE_LIST_FIELDS,
    _normalize_supporting_data,
    _normalize_direction_candidate,
    _normalize_integration_scored_candidates,
    _bounded_brief_fallback,
    _format_database_priors_block,
    _build_default_bio_tasks,
)


def _synthesis_report_chapter(data, response, catalog, round_number):
    """Recover an unambiguous separately fenced chapter without merging JSON."""
    raw = data.get("report_chapter")
    if isinstance(raw, str):
        try:
            raw = loads_llm_json(raw)
        except json.JSONDecodeError:
            pass
    if raw is None:
        candidates = []
        for match in re.finditer(
            r"^```(?:json)?[ \t]*\r?\n(.*?)^```[ \t]*$",
            response, re.MULTILINE | re.DOTALL | re.IGNORECASE,
        ):
            try:
                candidate = loads_llm_json(match.group(1))
            except json.JSONDecodeError:
                continue
            if (isinstance(candidate, dict) and "summary" not in candidate
                    and "title" in candidate and "blocks" in candidate):
                chapter = assemble_round_chapter(
                    candidate, catalog, data.get("summary", ""), round_number,
                )
                if chapter.source == "pi":
                    candidates.append(chapter)
        if len(candidates) == 1:
            return candidates[0]
    # The existing assembler validates structure, resolves catalog IDs, and
    # preserves unreferenced evidence. Invalid or ambiguous chapters fall back.
    return assemble_round_chapter(raw, catalog, data.get("summary", ""), round_number)


class SynthesisMixin:
    """Round synthesis, cross-modal synthesis, and the final summary."""

    async def synthesize_round(
        self,
        state: AnalysisState,
        pathology_result: Optional[str] = None,
        bioinformatics_result: Optional[str] = None,
        biochemistry_result: Optional[str] = None,
        literature_result: Optional[str] = None,
        research_direction: str = "",
        cross_modal_context: str = "",
        claims_out: Optional[List[Dict[str, Any]]] = None,
        claim_relations_out: Optional[List[Dict[str, Any]]] = None,
    ) -> RoundResult:
        """
        Synthesize results from all agents for a round

        Args:
            state: Current analysis state
            *_result: Results from each agent

        Returns:
            RoundResult with synthesis
        """
        self.refresh_runtime_config_if_needed()
        logger.info(f"[PI] Synthesizing round {state.current_round} results")

        # Reset message history — the prompt below embeds full state context,
        # so prior chat history is unnecessary and wastes tokens
        self.reset_history()

        # Build previous rounds context for redundancy avoidance
        previous_context = ""
        if state.round_results:
            from ...services.lineage_visibility import (
                records_for_current_lineage,
            )

            prev_parts = []
            for prev_round in records_for_current_lineage(
                state.round_results, state,
            ):
                all_findings = (
                    prev_round.pathology_findings[:3]
                    + prev_round.bioinformatics_findings[:3]
                    + prev_round.biochemistry_findings[:3]
                    + prev_round.literature_findings[:3]
                )
                prev_parts.append(
                    f"### Round {prev_round.round_number}\n"
                    f"**Summary**: {prev_round.pi_summary[:500] if prev_round.pi_summary else 'N/A'}\n"
                    f"**Key findings**: {'; '.join(str(f) if not isinstance(f, str) else f for f in all_findings) if all_findings else 'None'}\n"
                    f"**Tasks assigned**: {'; '.join(prev_round.next_steps[:8]) if prev_round.next_steps else 'None'}"
                )
            previous_context = "\n\n## Previous Rounds Summary\n" + "\n\n".join(prev_parts)

        cross_modal_section = ""
        if cross_modal_context and cross_modal_context.strip():
            cross_modal_section = (
                "\n## Cross-Modal Evidence Audit\n"
                "The following cross-modal evidence matrix was computed from this round's "
                "multi-modal results. Use it to surface mechanisms supported across modalities:\n"
                f"{cross_modal_context}\n"
            )

        claims_block = ""
        try:
            from ...services.claim_ledger import (
                claim_prompt_projection,
                scope_for_state,
            )
            from ...services.literature_ledger import (
                consultation_projection,
                consultation_rows,
            )
            from ...services.lineage_visibility import record_visible_for_state

            scope = scope_for_state(state)
            visible_claims = claim_prompt_projection(
                state, scope=scope, limit=40,
                include_lifecycles=("active", "provisional"),
            )
            references = [
                {
                    "reference_id": str(ref.id),
                    "pmid": str(ref.pmid or ""),
                    "title": str(ref.title or "")[:300],
                    "year": str(ref.year or ""),
                    "source": str(ref.source_kind),
                }
                for ref in (getattr(state, "literature_references", None) or [])
                if record_visible_for_state(ref, state)
            ][-40:]
            consultations = consultation_projection(
                state, consultation_rows(state)[-2:],
            )
            claims_block = (
                "\n## Existing visible claims and stored sources\n"
                + json.dumps(
                    {
                        "claims": visible_claims,
                        "literature_references": references,
                        "literature_consultations": consultations,
                    },
                    ensure_ascii=False,
                    default=str,
                )[:24_000]
                + "\n"
            )
        except Exception:
            claims_block = ""

        prompt = f"""
## Project Information
Project Name: {state.name}
Research Objective: {state.initial_instruction}
{previous_context}
{cross_modal_section}
This is the results summary for Round {state.current_round}. Please synthesize:

## Biochemistry Analysis Results
{biochemistry_result or "No new results"}

## Pathology Analysis Results
{pathology_result or "No new results"}

## Bioinformatics Analysis Results
{bioinformatics_result or "No new results"}
{EVIDENCE_REVIEW_GUIDANCE}

## Literature Research Results
{literature_result or "No new results"}
{claims_block}
Please provide comprehensive analysis in JSON format:
{{
    "summary": "Summary of this round",
    "biochemistry_findings": ["biochemistry finding 1", ...],
    "pathology_findings": ["pathology finding 1", ...],
    "bioinformatics_findings": ["bioinformatics finding 1", ...],
    "literature_findings": ["literature finding 1", ...],
    "conflicts": [
        {{"description": "conflict description", "resolution": "solution", "agents": ["agent1", "agent2"]}}
    ],
    "next_biochemistry": ["next biochemistry task"],
    "next_pathology": ["next pathology task"],
    "next_bioinformatics": ["next bioinformatics task"],
    "next_literature": ["next literature topic"],
    "new_findings": true/false,
    "should_stop": true/false,
    "stop_reason": "reason for stopping (if applicable)",
    "agents_for_next_round": ["bioinformatics", ...],
    "reanalysis_agents": ["pathology", ...],
    "proposed_claims": [
        {{"claim_key": "c1", "text": "...",
          "status": "candidate" | "supported" | "refuted" | "inconclusive" | "withdrawn",
          "status_reason": "...", "core": false,
          "evidence": [{{"kind": "finding" | "figure" | "table" | "score" | "literature" | "pathology" | "biochemistry" | "cross_modal",
                        "ref": {{"finding_id": "..."}},
                        "stance": "supports" | "contradicts" | "context",
                        "strength": "strong" | "moderate" | "weak",
                        "rationale": "..."}}]}}
    ],
    "claim_relations": [{{"from_claim": "c1", "to_claim": "c2",
                         "relation": "aggregates" | "depends_on" | "contradicts"}}]
}}

Claim rules: `proposed_claims` and `claim_relations` are optional. The host
validates only exact stored IDs and technical source resolution; status,
stance, strength and rationale are your scientific assessment. Never invent an
ID. A block's `claim_ids` and the chapter's `conclusion_claim_ids` may name an
existing visible claim id or a local `claim_key` from this same response; they
are report citations only and are not evidence by themselves.

IMPORTANT: When generating next_* tasks:
- Do NOT repeat tasks already completed in previous rounds
- Only propose NEW directions, deeper investigations, or follow-up analyses
- If a previous round already completed standard processing (QC, clustering, cell annotation), do NOT re-assign these
- Focus next_* on specific hypotheses, pathway analyses, or validation tasks based on current findings

IMPORTANT for next_literature topics:
- Each topic should be a specific, searchable research question (e.g., "Role of <cell type> state transition in <tissue> under <condition>")
- Include biological context (disease name, tissue, species) in each topic
- Focus on filling knowledge GAPS identified in this round's literature findings
- Avoid overly broad topics or raw gene lists

IMPORTANT: agents_for_next_round vs reanalysis_agents:
- agents_for_next_round: which agents should RUN in the next round (general control)
  - "bioinformatics" MUST ALWAYS be included (it is the core analysis agent)
  - Only include "pathology"/"biochemistry" if NEW data needs processing
- reanalysis_agents: agents needing re-analysis of EXISTING data with different parameters/perspectives
  - Only use when NO new data but re-analysis is needed (e.g., "pathology" to re-examine existing images)
  - Example: "pathology" to re-examine existing images with different staining analysis
- EXCLUDE agents with no meaningful new work to save time and resources
"""

        # Add phase-specific synthesis instructions
        if state.analysis_phase == AnalysisPhase.EXPLORATION:
            prompt += """
EXPLORATION PHASE — additional synthesis requirements:
- Summarize ALL findings comprehensively, without hypothesis bias
- Highlight unexpected or surprising findings specifically
- Flag data quality concerns (clusters with very few cells, poor QC metrics)
- Note any low-confidence cell annotations
- In next_* tasks: suggest potential research directions for the Innovation phase
"""
        else:
            direction_ctx = research_direction or state.current_round_direction or "PI-selected direction"
            prompt += f"""
INNOVATION PHASE — focused synthesis:
- Current research direction: {direction_ctx}
- Prioritize findings relevant to the current direction for hypothesis evaluation,
  but additionally surface any cross-modal mechanisms that are supported by evidence
  from two or more independent sources, even if those mechanisms are outside the
  current direction. Flag such mechanisms with their evidence sources.
- Evaluate whether the hypothesis is supported or contradicted by the evidence
- Suggest deeper follow-up analyses within this specific direction
"""

        # Compose the reusable chapter in this same PI synthesis call.
        catalog = round_artifact_catalog(state)
        prompt += chapter_prompt(catalog, state=state)

        # Try up to 2 times if response is empty
        max_retries = 2
        response = ""
        for attempt in range(max_retries):
            response = await self.chat(prompt, temperature=0.3)
            if response and response.strip():
                break
            logger.warning(f"[PI] Empty response on synthesis attempt {attempt + 1}, retrying...")
            # Remove failed attempt from history to avoid pollution
            self.rollback_last_turn()
            await asyncio.sleep(1)  # Brief delay before retry

        # Use base class safe JSON parser
        data = self._safe_parse_json(response, default={})

        if data and "summary" in data:
            chapter = _synthesis_report_chapter(
                data, response, catalog, state.current_round,
            )
            if chapter.source == "fallback":
                repair_prompt = (
                    "The report_chapter in your previous synthesis could not be "
                    "validated as a JSON object with a nonempty title and blocks. "
                    "Correct only that chapter using the analysis and artifact "
                    "catalog already provided. Return exactly one JSON object "
                    "with a report_chapter field whose value is an object with "
                    "title, blocks (each with text and artifact_ids), and "
                    "conclusions. Do not encode report_chapter as a string, "
                    "repeat the synthesis fields, or invent artifact IDs."
                )
                try:
                    repair_response = await self.chat(repair_prompt, temperature=0.3)
                except UpstreamExhaustedError as exc:
                    logger.warning(
                        "[PI] Round %s report chapter repair call failed: %s",
                        state.current_round, exc,
                    )
                else:
                    repair_data = self._safe_parse_json(repair_response, default={})
                    if isinstance(repair_data, dict):
                        repaired = _synthesis_report_chapter(
                            repair_data, repair_response, catalog, state.current_round,
                        )
                        if repaired.source == "pi":
                            chapter = repaired
                if chapter.source == "fallback":
                    logger.warning(
                        "[PI] Round %s report chapter remained invalid after one repair attempt",
                        state.current_round,
                    )
            # Ensure bioinformatics is always included in agents_for_next_round
            agents_next = data.get("agents_for_next_round",
                ["bioinformatics", "pathology", "biochemistry", "literature"])
            if "bioinformatics" not in agents_next:
                agents_next.insert(0, "bioinformatics")

            reanalysis_next = data.get("reanalysis_agents", [])
            if claims_out is not None:
                raw_claims = data.get("proposed_claims")
                if isinstance(raw_claims, list):
                    claims_out.extend(
                        dict(item) for item in raw_claims[:40]
                        if isinstance(item, dict)
                    )
            if claim_relations_out is not None:
                raw_relations = data.get("claim_relations")
                if isinstance(raw_relations, list):
                    claim_relations_out.extend(
                        dict(item) for item in raw_relations[:100]
                        if isinstance(item, dict)
                    )

            return RoundResult(
                round_number=state.current_round,
                pathology_findings=data.get("pathology_findings", []),
                bioinformatics_findings=data.get("bioinformatics_findings", []),
                biochemistry_findings=data.get("biochemistry_findings", []),
                literature_findings=data.get("literature_findings", []),
                pi_summary=data.get("summary", ""),
                report_chapter=chapter,
                conflicts=data.get("conflicts", []),
                next_steps=self._extract_next_steps(data),
                new_findings=data.get("new_findings", True),
                should_stop=bool(data.get("should_stop", False)),
                stop_reason=str(data.get("stop_reason", "") or ""),
                agents_for_next_round=agents_next,
                reanalysis_agents=reanalysis_next,
            )

        # The raw response remains in the recorded LLM exchange. Do not turn
        # malformed JSON or unexpected prose into a report-ready conclusion.
        if response and response.strip():
            summary = (
                f"Round {state.current_round} PI synthesis could not be parsed. "
                "No synthesized conclusion is available; retained agent findings "
                "and artifact captions remain available for review."
            )
            return RoundResult(
                round_number=state.current_round,
                pi_summary=summary,
                report_chapter=assemble_round_chapter(
                    None, catalog, summary, state.current_round,
                ),
                new_findings=True,
                reanalysis_agents=[]
            )

        # If response is completely empty, create a fallback summary
        logger.error(f"[PI] Failed to get synthesis response after {max_retries} attempts")
        return RoundResult(
            round_number=state.current_round,
            pi_summary=f"Round {state.current_round} analysis completed. Results collected from agents pending synthesis.",
            report_chapter=assemble_round_chapter(
                None, catalog, "PI synthesis was unavailable; no new conclusion was recorded.",
                state.current_round,
            ),
            new_findings=True,
            reanalysis_agents=[]
        )

    async def propose_integration_claims(
        self,
        state: AnalysisState,
        directions_with_results: Any,
        integration_report: str,
        claims_out: Optional[List[Dict[str, Any]]] = None,
        claim_relations_out: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """One bounded strict-JSON claim proposal over an integration report.

        Traceability extraction only: a failure returns a technical error and
        writes no claims; it never fails the scientific integration.
        """
        self.refresh_runtime_config_if_needed()
        try:
            from ...services.claim_ledger import claim_prompt_projection
            from ...services.literature_ledger import (
                consultation_projection,
                consultation_rows,
            )
            from ...services.lineage_visibility import record_visible_for_state

            visible = {
                "claims": claim_prompt_projection(
                    state, limit=40,
                    include_lifecycles=("active", "provisional"),
                ),
                "literature_references": [
                    {
                        "reference_id": str(ref.id),
                        "pmid": str(ref.pmid or ""),
                        "title": str(ref.title or "")[:300],
                    }
                    for ref in (getattr(state, "literature_references", None) or [])
                    if record_visible_for_state(ref, state)
                ][-40:],
                "literature_consultations": consultation_projection(
                    state, consultation_rows(state)[-2:],
                ),
            }
        except Exception:
            visible = {"claims": []}
        prompt = f"""You are the PI extracting traceable claims from a supplied
integration report. Do not rewrite the report. Return strict JSON only.

Directions with results:
{json.dumps(directions_with_results, ensure_ascii=False, default=str)[:12000]}

Integration report:
{str(integration_report or "")[:24000]}

Visible claims/sources:
{json.dumps(visible, ensure_ascii=False, default=str)[:16000]}

Return:
{{"proposed_claims": [{{"claim_key":"c1","text":"...","status":"candidate" | "supported" | "refuted" | "inconclusive" | "withdrawn","status_reason":"...","core":false,"evidence":[{{"kind":"finding" | "figure" | "table" | "score" | "literature" | "pathology" | "biochemistry" | "cross_modal","ref":{{...}},"stance":"supports" | "contradicts" | "context","strength":"strong" | "moderate" | "weak","rationale":"..."}}]}}],"claim_relations":[{{"from_claim":"c1","to_claim":"c2","relation":"aggregates" | "depends_on" | "contradicts"}}]}}

Use only exact visible/report IDs. Status/stance/strength are your assessments;
the host validates identity only. Omit claims when the report has no traceable
support; never invent evidence."""
        from ...workflow.helpers import (
            WorkflowSupersededError, WorkflowTerminatedError,
        )
        try:
            raw = await self.chat_without_history(prompt, temperature=0.2)
            parsed = self._safe_parse_json(raw, default={})
        except (WorkflowTerminatedError, WorkflowSupersededError,
                asyncio.CancelledError, GeneratorExit):
            raise
        except Exception as exc:
            return {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}"[:1000],
            }
        if (
            not isinstance(parsed, dict)
            or (
                "proposed_claims" not in parsed
                and "claim_relations" not in parsed
            )
        ):
            return {"status": "failed", "error": "unparseable_claim_proposal"}
        claims = parsed.get("proposed_claims")
        relations = parsed.get("claim_relations")
        if claims_out is not None and isinstance(claims, list):
            claims_out.extend(
                dict(item) for item in claims[:40] if isinstance(item, dict)
            )
        if claim_relations_out is not None and isinstance(relations, list):
            claim_relations_out.extend(
                dict(item) for item in relations[:100]
                if isinstance(item, dict)
            )
        return {"status": "completed", "error": ""}

    async def build_cross_modal_synthesis(
        self,
        state: AnalysisState,
        current_direction: str,
        current_agent_raw: Dict[str, Any],
        literature_context: str,
        biochemistry_raw: str,
    ) -> "CrossModalSynthesis":
        """Run a single LLM call over a wide input surface (raw agent result
        dicts + bounded literature context + raw biochemistry measurements) to
        produce a cross-modal evidence matrix and honestly-graded mechanism
        candidates. Mechanism-agnostic: no preset pathway/gene/mechanism names.
        """
        self.refresh_runtime_config_if_needed()
        self.reset_history()

        # Accumulated round results (findings + pi_summary) for cross-round context
        rounds_text = []
        for r in state.round_results:
            all_findings = (
                (r.pathology_findings or [])[:5]
                + (r.bioinformatics_findings or [])[:5]
                + (r.biochemistry_findings or [])[:5]
                + (r.literature_findings or [])[:5]
            )
            rounds_text.append(
                f"### Round {r.round_number} (direction: {r.direction or 'N/A'})\n"
                f"PI summary: {(r.pi_summary or 'N/A')[:600]}\n"
                f"Findings: {'; '.join(str(f) for f in all_findings) if all_findings else 'None'}\n"
                f"Suggested future work (next_steps): {'; '.join((r.next_steps or [])[:10]) if r.next_steps else 'None'}"
            )
        accumulated = "\n\n".join(rounds_text) if rounds_text else "None"

        try:
            current_raw_text = json.dumps(current_agent_raw, ensure_ascii=False, default=str)
        except Exception:
            current_raw_text = str(current_agent_raw)
        # Safety cap on raw dump (~24K chars) to avoid runaway prompts
        current_raw_text = current_raw_text[:24000]

        prompt = f"""You are the PI performing a cross-modal mechanism audit. Correlate evidence ACROSS the four data modalities (biochemistry, pathology, bioinformatics, literature) and propose candidate biological mechanisms, each with honestly-graded evidence.

## Project Context
Project: {state.name}
Research objective: {state.initial_instruction}
Current research direction: {current_direction or "N/A"}

## Accumulated Round Results
{accumulated}

## Current Round Agent Results (raw)
{current_raw_text or "None"}

## Literature Context (current round, bounded)
{literature_context or "None"}

## Biochemistry Raw Measurements (current round)
{biochemistry_raw or "None"}

## Output JSON Schema
{{
    "matrix_markdown": "Markdown table string",
    "candidates": [{{
        "theme": "...",
        "mechanism_statement": "...",
        "supporting_evidence": [{{"source": "biochemistry|pathology|bioinformatics|literature", "evidence": "concrete observation", "strength": "strong|moderate|weak", "limitation": "..."}}],
        "evidence_consistency": "high|medium|low|conflicting",
        "confidence": "high|medium|low",
        "novelty_relative_to_current_direction": "high|medium|low",
        "relation_to_current_direction": "central|complementary|downstream|alternative|uncovered",
        "missing_evidence": ["..."],
        "report_recommendation": "headline|secondary|future_direction|do_not_emphasize"
    }}],
    "excluded_or_low_support_themes": ["..."]
}}

## Constraints
- {MECHANISM_EVIDENCE_POLICY}
- {EVIDENCE_REVIEW_GUIDANCE}
- Do not invent mechanism names, pathways, gene sets, genes, PMIDs, or values that are absent from the supplied evidence.
- The matrix_markdown column headers must reflect the four agent sources plus an evidence-consistency column, in the same language as this prompt. Do not hardcode labels.
- Each candidate must draw evidence from at least TWO different sources, and at least one must be an experimental-data agent (biochemistry, pathology, or bioinformatics) — not purely literature.
- Each supporting_evidence item must cite a concrete observation (value, gene, pathway, morphological feature, PMID), not a vague summary.
- STRICT evidentiary separation: items that appear only as suggested future experiments (in next_steps or data_requests) can ONLY populate missing_evidence, never supporting_evidence. A candidate built mainly from suggested future experiments must have confidence="low" and report_recommendation="future_direction" unless independent observed data also supports it.
- Populate missing_evidence for every candidate, including the ones you grade high: an evidence gap is reported ALONGSIDE the verdict, not instead of it. A gap lowers confidence and bounds the claim; it does not turn a well-supported candidate back into an open question.
- Return a SINGLE JSON object. Do NOT include example candidates or invented mechanisms.
"""

        response = await self.chat(prompt, temperature=0.3)
        return self._parse_cross_modal_response(response)

    def _parse_cross_modal_response(self, response: str) -> "CrossModalSynthesis":
        data = self._safe_parse_json(response, default=None)
        if not isinstance(data, dict) or "parse_error" in data:
            # Entire response unparseable: keep raw text capped at 20K chars
            raw = data.get("raw_response", response) if isinstance(data, dict) else response
            return CrossModalSynthesis(
                matrix_markdown=(raw or "")[:20000],
                candidates=[],
                excluded_or_low_support_themes=[],
            )
        matrix = data.get("matrix_markdown")
        if not isinstance(matrix, str):
            matrix = ""
        candidates = []
        for entry in (data.get("candidates") or []):
            try:
                candidates.append(CrossModalMechanismCandidate(**entry))
            except Exception:
                logger.warning("[PI] Skipping unparseable cross-modal candidate entry")
                continue
        excluded = data.get("excluded_or_low_support_themes") or []
        if not isinstance(excluded, list):
            excluded = []
        return CrossModalSynthesis(
            matrix_markdown=matrix,
            candidates=candidates,
            excluded_or_low_support_themes=excluded,
        )

    async def generate_final_summary(self, state: AnalysisState) -> str:
        """
        Generate final summary of the entire analysis

        Args:
            state: Final analysis state

        Returns:
            Final summary text
        """
        logger.info(f"[PI] Generating final summary after {len(state.round_results)} rounds")
        # Reset message history — the prompt below embeds full state context
        self.reset_history()
        # Build summary of all rounds
        rounds_summary = []
        for result in state.round_results:
            execution_linkage = {
                True: "all structured findings linked to current successful receipts",
                False: "one or more findings lack a current successful receipt",
                None: "unknown (not recorded)",
            }.get(result.bioinformatics_evidence_verified, "unknown")
            linked_count = getattr(
                result, "bioinformatics_evidence_linked_count", None
            )
            total_count = getattr(
                result, "bioinformatics_evidence_total_count", None
            )
            linkage_counts = (
                f"{linked_count}/{total_count}"
                if isinstance(linked_count, int)
                and not isinstance(linked_count, bool)
                and isinstance(total_count, int)
                and not isinstance(total_count, bool)
                else "unknown (not recorded)"
            )
            rounds_summary.append(f"""
### Round {result.round_number}
**Round status**: {result.round_status}; evidence status: {result.evidence_status}
**Bioinformatics execution linkage**: {execution_linkage}
**Linked findings**: {linkage_counts}
**Evidence notes**: {'; '.join(result.evidence_notes) if result.evidence_notes else 'None'}
**Pathology findings**: {', '.join(str(f) for f in result.pathology_findings) if result.pathology_findings else 'None'}
**Bioinformatics findings**: {', '.join(str(f) for f in result.bioinformatics_findings) if result.bioinformatics_findings else 'None'}
**Biochemistry findings**: {', '.join(str(f) for f in result.biochemistry_findings) if result.biochemistry_findings else 'None'}
**Literature findings**: {', '.join(str(f) for f in result.literature_findings) if result.literature_findings else 'None'}
**PI Summary**: {result.pi_summary}
""")

        # Cross-modal mechanism candidate context (primary; lightweight literature fallback).
        # O5: gate on at least one *candidate*, not merely a CrossModalSynthesis object.
        # A synthesis with an empty candidates list carries no narrative value, so fall
        # back to the lightweight literature summary instead of emitting an empty header.
        cross_modal_block = ""
        # Prior emphasis decisions are context for the PI, not evidence filters.
        cm_parts = []
        for r in state.round_results:
            cms = r.cross_modal_synthesis
            if not cms or not cms.candidates:
                continue
            displayable = cms.candidates
            if not cm_parts:
                cm_parts.append("\n## Cross-Modal Mechanism Candidates (persisted audit)")
            cm_parts.append(f"\n### From Round {r.round_number}")
            for c in displayable:
                ev = "; ".join(
                    f"{e.source}: {e.evidence} ({e.strength})" for e in c.supporting_evidence
                ) or "N/A"
                cm_parts.append(
                    f"- **{c.theme}** — {c.mechanism_statement}\n"
                    f"  Evidence: {ev}\n"
                    f"  Confidence: {c.confidence}; consistency: {c.evidence_consistency}; "
                    f"relation: {c.relation_to_current_direction}; recommendation: {c.report_recommendation}\n"
                    f"  Missing evidence: {'; '.join(c.missing_evidence) or 'None'}"
                )
        if cm_parts:
            cross_modal_block = "\n".join(cm_parts)
        else:
            # Fallback: lightweight literature context summary
            lit_parts = []
            for rep in state.literature_reports:
                excerpt = (rep.report or "")[:500]
                sigs = ""
                if rep.mechanism_signals:
                    sigs = " | signals: " + "; ".join(s.mechanism for s in rep.mechanism_signals)
                lit_parts.append(f"- {rep.topic}: {excerpt}{sigs}")
            if lit_parts:
                cross_modal_block = "\n## Literature Context Summary\n" + "\n".join(lit_parts)

        mech_lines = []
        # Use the selected-direction projection rather than a recency slice. An
        # early direction remains part of the final PI context even after later
        # rounds, while the projection itself applies lineage and per-direction
        # bounds and retains source execution references and limiting evidence.
        for projection in collect_direction_projections(state):
            # Render the source briefs once below, within one final-context budget.
            # These projections are disposable copies, not persisted round state.
            for projected_round in projection.get("rounds") or []:
                projected_round.pop("evidence_briefs", None)
            block = build_direction_projection_block(projection, max_chars=5000)
            if block:
                mech_lines.append(block)
        if not mech_lines:
            # Legacy records may have mechanism programs but no direction key.
            # Preserve that evidence without silently discarding older rounds.
            for result in state.round_results:
                for program in (getattr(result, "data_driven_mechanism_programs", []) or [])[:3]:
                    program_text = program.to_prompt_text(
                        style="compact",
                        max_observations=2,
                        max_genes=8,
                        max_alternatives=2,
                        max_missing=2,
                    )
                    mech_lines.append(f"- {program_text}")
        mechanism_block = ""
        if mech_lines:
            mechanism_block = (
                "\n## Data-Driven Mechanism Programs (candidates, NOT confirmed)\n"
                "Classify each program as one of: covered (already a current direction's "
                "mechanism), integrated (cross-modally supported), uncovered candidate "
                "(distinct evidence not yet pursued), or future/new direction. Use hypothesis "
                "wording; never present a program as a confirmed mechanism.\n"
                + "\n".join(mech_lines)
            )

        # integration insights into the final report so they are not lost.
        integration_block = build_integration_block(state, style="final")
        evidence_briefs = render_evidence_briefs([
            record for result in state.round_results
            for record in result.bioinformatics_finding_records
        ], max_chars=8000)

        prompt = f"""
Based on all the analysis results below, write a complete analysis report:

## Project Information
Project Name: {state.name}
Research Objective: {state.initial_instruction}

## Results from All Rounds
{''.join(rounds_summary)}
{cross_modal_block}{mechanism_block}{integration_block}
{evidence_briefs}

## Mechanism Naming and Hypothesis Policy
{MECHANISM_EVIDENCE_POLICY}
{EVIDENCE_REVIEW_GUIDANCE}

Please write a well-structured analysis report including:
1. Research Overview
2. Key Findings
   - Pathological phenotype
   - Single-cell transcriptomic features
   - Biochemical indicator changes
3. Molecular Mechanism Analysis
4. Conclusions: where the evidence ranks the candidate mechanisms, name the
   most probable one and label it as an inference with its residual
   uncertainty. Do not restate as an open question something the analysis has
   already ranked.
5. Limitations and Future Directions
6. Cross-Modal Mechanism Candidates: for any candidate above, present it with its
   evidence sources, confidence, and explicitly labeled evidence gaps. Present
   low-confidence candidates as "hypotheses with evidence gaps", NOT confirmed conclusions.

Any round marked partial must remain explicitly partial. When bioinformatics execution
linkage is false or absent, state the concrete missing linkage and do not describe the
affected claims as validated, confirmed, causal, dominant, or independently replicated.

Please write in academic paper style.
"""

        # Try up to 2 times if response is empty
        max_retries = 2
        response = ""
        for attempt in range(max_retries):
            response = await self.chat(prompt, temperature=0.3)
            if response and response.strip():
                return response
            logger.warning(f"[PI] Empty response on final summary attempt {attempt + 1}, retrying...")
            self.rollback_last_turn()
            await asyncio.sleep(1)

        # If all retries failed, generate a basic summary from round results
        logger.error(f"[PI] Failed to generate final summary after {max_retries} attempts, using fallback")
        fallback_parts = [
            f"# Analysis Summary for {state.name}\n",
            f"## Research Objective\n{state.initial_instruction}\n",
            f"## Analysis Rounds: {len(state.round_results)}\n"
        ]
        for r in state.round_results:
            fallback_parts.append(f"\n### Round {r.round_number}\n{r.pi_summary or 'No summary available'}\n")

        return "\n".join(fallback_parts)

    async def analyze_direction_correlations(
        self,
        state: AnalysisState,
        directions_with_results: List[Dict]
    ) -> str:
        """
        Analyze correlations and complementarity between multiple research directions.
        Called after all selected directions have been analyzed.

        Args:
            state: Current analysis state
            directions_with_results: List of dicts with keys:
                - direction: str
                - notes: str
                - round_summary: str (PI summary from that direction's round)

        Returns:
            Correlation analysis text (markdown formatted)
        """
        logger.info(f"[PI] Analyzing correlations between {len(directions_with_results)} directions")
        self.reset_history()

        directions_text = ""
        partial_inputs = False
        for i, d in enumerate(directions_with_results, 1):
            findings = "\n".join(
                f"- {item}" for item in (d.get("available_findings") or [])
            ) or "- No retained findings"
            gaps = "\n".join(
                f"- {item}" for item in (d.get("evidence_gaps") or [])
            ) or "- No recorded gap"
            partial_inputs = partial_inputs or (
                d.get("round_status") != "completed"
                or d.get("evidence_status") != "substantive"
                or d.get("direction_coverage_eligible") is not True
            )
            directions_text += f"""
### Direction {i}: {d.get('direction', 'Unknown')}
**User Notes**: {d.get('notes', 'None')}
**Round / status**: {d.get('round_number', 'N/A')} / {d.get('round_status', 'unknown')}
**Evidence status**: {d.get('evidence_status', 'unknown')}
**Coverage eligible**: {d.get('direction_coverage_eligible', False)}
**Analysis Summary**: {d.get('round_summary', 'No summary available')[:2000]}
**Available Findings**:
{findings}
**Evidence Gaps**:
{gaps}
{render_evidence_briefs(d.get('finding_records'), max_chars=4000)}
"""

        evidence_instruction = (
            "One or more directions are partial. Integrate only the available "
            "findings, do not infer missing results, and include one final "
            "'Evidence Coverage and Limitations' section that names the gaps."
            if partial_inputs else
            "All directions have substantive eligible evidence; still distinguish "
            "observations from hypotheses."
        )

        prompt = f"""You are the PI analyzing the relationships between multiple research directions that were independently investigated.

## Project: {state.name}
## Research Objective: {state.initial_instruction}

## Directions Analyzed
{directions_text}

## Evidence Handling
{evidence_instruction}
{EVIDENCE_REVIEW_GUIDANCE}

Analyze the correlations, complementarity, and potential synergies between these research directions:

1. **Shared Mechanisms**: Do any directions share underlying molecular mechanisms or pathways?
2. **Complementary Evidence**: Do findings from one direction support or strengthen conclusions from another?
3. **Contradictions**: Are there any contradictory findings between directions that need resolution?
4. **Integrated Hypothesis**: Can you formulate an integrated hypothesis that connects the key findings from all directions?
5. **Recommended Next Steps**: Based on the combined findings, what would you recommend as the most impactful follow-up studies?

Provide your analysis in a clear, structured markdown format.
"""

        response = await self.chat(prompt, temperature=0.3)
        return response

    @staticmethod
    def _format_completed_results(completed_results: Dict[str, List[str]]) -> str:
        """Render completed-agent findings into a markdown summary for planning
        prompts. Each agent contributes up to 5 findings, truncated to 200 chars."""
        parts = []
        for key, findings in (completed_results or {}).items():
            label = key.replace("_findings", "").capitalize()
            parts.append(
                f"### {label} Findings\n"
                + "\n".join(f"- {f[:200]}" for f in findings[:5])
            )
        return "\n\n".join(parts)
