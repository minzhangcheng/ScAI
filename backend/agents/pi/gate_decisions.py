"""Nonlegacy GateDecision policy calls composed into PIAgent."""
from __future__ import annotations

import json
from typing import Any, Dict, Optional

from ...models.schemas import (
    AnalysisState,
    EscalationOption,
    EscalationQuestion,
    GateDecision,
)
from ...services.gate_decisions import effective_gate_mandate
from ...utils.direction_payload import investigated_direction_texts
from .gate_context import render_gate_context

_ACTION_ALTS = {
    "plan_review": (
        '{"action":"approve"}', '{"action":"skip"}',
    ),
    "annotation": (
        '{"action":"accept_pi_labels"}',
        '{"action":"supplementary","request_text":"<bounded request>"}',
    ),
    "direction": (
        '{"action":"select","selections":[{"direction":"<exact candidate text>",'
        '"notes":"..."}],"rejected_directions":[],"decision_outcome":'
        '"selected|none_selected"}',
        '{"action":"supplementary","request_text":"<bounded request>"}',
    ),
    "round_acceptance": (
        '{"action":"continue"}', '{"action":"stop"}',
        '{"action":"supplementary","request_text":"<bounded request>"}',
    ),
    "integration": (
        '{"action":"select","selections":[{"direction":"<exact candidate text>",'
        '"notes":"..."}],"rejected_directions":[]}',
        '{"action":"finalize"}',
    ),
}

_USER_OPTION_ALTS = {
    "plan_review": (
        '{"action":"approve"}', '{"action":"skip"}',
        '{"action":"modify","user_input":"<bounded instruction>"}',
    ),
    "annotation": (
        '{"action":"confirm","overrides":[]}',
        '{"action":"supplementary","request_text":"<bounded request>"}',
    ),
    "direction": (
        '{"action":"select","selections":[...],"decision_outcome":'
        '"selected|none_selected"}',
        '{"action":"supplementary","request_text":"<bounded request>"}',
        # Judgement questions may also offer let_pi_decide.
    ),
    "round_acceptance": (
        '{"action":"continue"}', '{"action":"stop"}',
        '{"action":"supplementary","request_text":"<bounded request>"}',
    ),
    "integration": (
        '{"action":"select","selections":[...]}', '{"action":"finalize"}',
    ),
}

_ACTION_ALTS["plan_revision"] = _ACTION_ALTS["plan_review"]
_USER_OPTION_ALTS["plan_revision"] = _USER_OPTION_ALTS["plan_review"]


def _is_supplementary(alternative: str) -> bool:
    return '"action":"supplementary"' in alternative


def _render_alternatives(
    gate: str, *, allow_supplementary: bool = True,
) -> str:
    return " or ".join(
        alternative for alternative in _ACTION_ALTS[gate]
        if allow_supplementary or not _is_supplementary(alternative)
    )


def _render_user_options(
    gate: str, *, allow_supplementary: bool = True,
) -> str:
    rendered = " or ".join(
        alternative for alternative in _USER_OPTION_ALTS[gate]
        if allow_supplementary or not _is_supplementary(alternative)
    )
    if gate == "direction":
        rendered += (
            '; judgement questions may also offer {"action":"let_pi_decide"}'
        )
    elif gate == "integration":
        rendered += (
            '; judgement questions may also offer {"action":"let_pi_decide"}'
        )
    return rendered


_ACTION_SCHEMA = {
    gate: _render_alternatives(gate) for gate in _ACTION_ALTS
}
_USER_OPTION_SCHEMA = {
    gate: _render_user_options(gate) for gate in _USER_OPTION_ALTS
}



class GateDecisionMixin:
    async def consult_bioinformatics_typed(
        self,
        state: AnalysisState,
        *,
        question: str,
        context: str,
        options: Any,
        mandate: Any = None,
    ) -> Dict[str, Any]:
        """Typed mid-batch guidance/escalation decision by the co-PI.

        This is used only by the supported text-plan executor path.  A prose
        marker is never parsed as an escalation; malformed output degrades to
        the ordinary string guidance callback path.
        """
        plan = getattr(state, "current_plan", None)
        plan_body = str(getattr(plan, "body", "") or "")
        mandate = mandate or getattr(state, "research_mandate", None)
        mandate_text = ""
        if mandate is not None:
            mandate_text = json.dumps(
                mandate.model_dump(mode="json"), ensure_ascii=False,
            )[:12000]
        prompt = f"""You are the co-PI advising the Bioinformatics executor during
one approved text-plan batch. The user is the PI and retains final authority.

Approved plan body:
{plan_body[:24000]}

Mandate:
{mandate_text}

Executor question:
{str(question)[:4000]}

Executor context:
{str(context)[:8000]}

Executor proposed options (bounded, may be empty):
{json.dumps(options, ensure_ascii=False, default=str)[:6000]}

Return strict JSON only, one of:
1) {{"outcome":"guidance","guidance":"specific bounded guidance"}}
2) {{"outcome":"escalate","proposed_category":"authority|judgement",
     "question":{{"text":"...","options":[{{"label":"...",
     "description":"...","action":{{...}}}}],"recommended":null,
     "why_asking":"...","impact_if_wrong":"..."}}}}

Escalation is for a genuine PI authority/judgement decision, not a routine
method choice. Provide 2-4 concrete options. Cite [red_line:<id>] or
[objective:<objective_id>] in why_asking when the mandate requires authority.
Never propose a material plan change here; that follows the existing explicit
plan-revision contract. Do not claim a scientific result is valid/invalid.
"""
        response = await self.chat_without_history(prompt, temperature=0.2)
        data = self._safe_parse_json(response, default={})
        if not isinstance(data, dict):
            return {"outcome": "invalid"}
        outcome = str(data.get("outcome") or "")
        if outcome == "guidance":
            guidance = str(data.get("guidance") or "").strip()
            if not guidance:
                return {"outcome": "invalid"}
            return {"outcome": "guidance", "guidance": guidance[:8000]}
        if outcome != "escalate":
            return {"outcome": "invalid"}
        raw_question = data.get("question")
        if not isinstance(raw_question, dict):
            return {"outcome": "invalid"}
        raw_options = raw_question.get("options")
        if not isinstance(raw_options, list) or not 2 <= len(raw_options) <= 4:
            return {"outcome": "invalid"}
        options_clean = []
        for item in raw_options:
            if not isinstance(item, dict):
                return {"outcome": "invalid"}
            label = str(item.get("label") or "").strip()
            action = item.get("action")
            if not label or not isinstance(action, dict) or not action:
                return {"outcome": "invalid"}
            options_clean.append({
                "label": label[:200],
                "description": str(item.get("description") or "")[:2000],
                "action": action,
            })
        recommended = raw_question.get("recommended", None)
        if recommended is not None and (
            not isinstance(recommended, int)
            or isinstance(recommended, bool)
            or not 0 <= recommended < len(options_clean)
        ):
            recommended = None
        category = str(data.get("proposed_category") or "judgement")
        if category not in {"authority", "judgement"}:
            category = "judgement"
        return {
            "outcome": "escalate",
            "proposed_category": category,
            "question": {
                "text": str(raw_question.get("text") or "").strip()[:2000],
                "options": options_clean,
                "recommended": recommended,
                "cited_red_lines": raw_question.get("cited_red_lines") or [],
                "cited_objective_id": raw_question.get("cited_objective_id"),
                "why_asking": str(
                    raw_question.get("why_asking") or ""
                )[:2000],
                "impact_if_wrong": str(
                    raw_question.get("impact_if_wrong") or ""
                )[:2000],
            },
        }

    async def _gate_policy_decision(
        self,
        state: AnalysisState,
        gate: str,
        evidence: str,
        *,
        gate_context: Optional[Dict[str, Any]] = None,
    ) -> Optional[GateDecision]:
        context = gate_context or {}
        mandate = context.get("mandate") or effective_gate_mandate(state, gate)
        from ...services.supplementary_budget import (
            budget_status,
            gate_supplementary_scope,
        )

        _stage, _scope, _round = gate_supplementary_scope(state, gate)
        status = budget_status(
            state, mandate=mandate, budget_scope_value=_scope,
        )
        remaining = int(status.get("cycles_remaining") or 0)
        wall_exhausted = bool(status.get("wall_clock_exhausted"))
        supplementary_blocked = bool(context.get("supplementary_budget_blocked"))
        allow_automatic_extras = (
            remaining > 0 and not wall_exhausted and not supplementary_blocked
        )
        budget_line = (
            "Shared execution-cycle budget (batch re-executions and automatic "
            f"supplementary analysis use the same allowance): {remaining} "
            f"cycle(s) remaining of {status.get('cycles_limit')}."
        )
        if supplementary_blocked:
            budget_line += (
                " A supplementary pass was interrupted by the wall-clock "
                "budget: do not propose a supplementary analysis, a time "
                "extension, or a delegation that could propose one. Decide "
                "with the available evidence or escalate a limited decision."
            )
        elif wall_exhausted:
            budget_line += (
                " The wall-clock budget is exhausted: do not propose a "
                "supplementary analysis or an extension; decide with the "
                "available evidence or escalate a limited decision."
            )
        elif remaining <= 0:
            budget_line += (
                " Automatic supplementary analysis is unavailable; you may "
                "still escalate so the PI can explicitly request one, and any "
                "such request does not consume a cycle."
            )
        delegation_line = (
            " Do not offer let_pi_decide when the supplementary wall-clock "
            "budget is blocked."
            if supplementary_blocked else ""
        )
        prompt = f"""{render_gate_context(state, gate, mandate=mandate, gate_context=context)}

## Budget
{budget_line}

## Gate evidence
{evidence}

## Decision
Choose exactly one control action from the allowed schema:
{_render_alternatives(gate, allow_supplementary=allow_automatic_extras)}

You may instead escalate one structured question to the PI. Escalation questions
must have 2-4 actionable user options, an in-range recommended index (or null),
why_asking, and impact_if_wrong. Each option.action must be one of the PI-facing
actions for this gate:
{_render_user_options(gate, allow_supplementary=not wall_exhausted and not supplementary_blocked)}
Cite [red_line:<id>] or [objective:<objective_id>] in why_asking when authority
is required. Do not offer let_pi_decide for a hard-trigger or authority
question; the PI must answer concretely there.{delegation_line}
Do not claim a scientific result is valid or invalid; decide only what this gate
should do next.

Return JSON only:
{{
  "gate": "{gate}",
  "outcome": "decide" | "escalate",
  "action": {{...}},
  "rationale": "short bounded explanation",
  "claim_ids": [],
  "question": {{
    "text": "...", "options": [{{"label":"...","description":"","action":{{...}}}}],
    "recommended": null, "why_asking": "...", "impact_if_wrong": "..."
  }} | null,
  "proposed_category": "authority" | "judgement" | null
}}
"""
        response = await self.chat(prompt, temperature=0.2)
        data = self._safe_parse_json(response, default={})
        if not isinstance(data, dict) or not data:
            return None
        try:
            decision = GateDecision.model_validate(data)
        except Exception:
            return None
        if decision.gate != gate:
            return None
        if decision.outcome == "decide":
            if not isinstance(decision.action, dict) or not decision.action:
                return None
            decision.question = None
            return decision
        question = decision.question
        if question is None or not (2 <= len(question.options) <= 4):
            return None
        if question.recommended is not None and not (
            0 <= question.recommended < len(question.options)
        ):
            return None
        for option in question.options:
            if not isinstance(option.action, dict) or not option.action:
                return None
        return decision

    async def gate_plan_decision(
        self,
        state: AnalysisState,
        plan,
        dialogue_round: int = 1,
        *,
        gate_context: Optional[Dict[str, Any]] = None,
    ) -> Optional[GateDecision]:
        from ...models.plan_text import plan_body
        from ...utils.formatting import render_plan_steps

        history = list(getattr(state, "plan_dialogue_history", None) or [])[-3:]
        body = plan_body(plan)
        if body:
            # Text plans are reviewed as the complete document; their empty
            # steps list is not the plan and must never be shown as "(none)".
            evidence = "\n".join([
                f"Plan id: {getattr(plan, 'id', '')}",
                f"Stage: {getattr(plan, 'stage', '')}",
                "Complete plan document:\n"
                + str(body)[:24000],
                "Recent dialogue: "
                + json.dumps(history, ensure_ascii=False, sort_keys=True)[:5000],
            ])
        else:
            evidence = "\n".join([
                f"Plan id: {getattr(plan, 'id', '')}",
                f"Stage: {getattr(plan, 'stage', '')}",
                f"Overview: {str(getattr(plan, 'overview', ''))[:1500]}",
                f"Steps:\n{render_plan_steps(getattr(plan, 'steps', []), budget=12000)}",
                "Recent dialogue: "
                + json.dumps(history, ensure_ascii=False, sort_keys=True)[:5000],
            ])
        gate = "plan_revision" if (gate_context or {}).get("gate") == "plan_revision" else "plan_review"
        return await self._gate_policy_decision(
            state, gate, evidence, gate_context=gate_context,
        )

    async def gate_annotation_decision(
        self,
        state: AnalysisState,
        *,
        gate_context: Optional[Dict[str, Any]] = None,
    ) -> Optional[GateDecision]:
        ann = getattr(state, "annotation_state", None)
        if ann is None:
            return None
        rows = []
        for cluster in (getattr(ann, "cluster_annotations", None) or [])[:100]:
            rows.append({
                "cluster_id": cluster.cluster_id,
                "cell_type": cluster.cell_type,
                "confidence": cluster.confidence,
                "alternative_cell_types": list(cluster.alternative_cell_types)[:5],
                "low_confidence_reason": str(cluster.low_confidence_reason)[:300],
                "requires_reclustering": bool(cluster.requires_reclustering),
            })
        evidence = "\n".join([
            f"Tissue: {ann.tissue}; organism: {ann.organism}",
            f"Validation status: {ann.validation_status}",
            f"Validation summary: {str(ann.validation_summary or '')[:1500]}",
            "Final annotations: "
            + json.dumps(rows, ensure_ascii=False, sort_keys=True)[:12000],
        ])
        return await self._gate_policy_decision(
            state, "annotation", evidence, gate_context=gate_context,
        )

    async def gate_direction_decision(
        self,
        state: AnalysisState,
        *,
        gate_context: Optional[Dict[str, Any]] = None,
    ) -> Optional[GateDecision]:
        report = getattr(state, "exploration_report", None)
        candidates = list(
            getattr(report, "research_direction_candidates", None) or []
            if report else []
        )
        evidence = "\n".join([
            f"Round: {state.current_round}",
            f"Summary: {str(getattr(report, 'pi_direction_assessment', '') or '')[:2000]}",
            "Candidates: "
            + json.dumps(candidates[:20], ensure_ascii=False, sort_keys=True)[:14000],
            "Prior committed directions: "
            + json.dumps(
                investigated_direction_texts(state)[-30:],
                ensure_ascii=False,
            )[:3000],
        ])
        return await self._gate_policy_decision(
            state, "direction", evidence, gate_context=gate_context,
        )

    async def gate_integration_decision(
        self,
        state: AnalysisState,
        scored_candidates,
        integration_report: str,
        *,
        gate_context: Optional[Dict[str, Any]] = None,
    ) -> Optional[GateDecision]:
        evidence = "\n".join([
            f"Integration cycle: {state.integration_cycle}",
            f"Report: {str(integration_report or '')[:5000]}",
            "Candidates: "
            + json.dumps(
                list(scored_candidates or [])[:20],
                ensure_ascii=False, sort_keys=True,
            )[:12000],
        ])
        return await self._gate_policy_decision(
            state, "integration", evidence, gate_context=gate_context,
        )

    async def review_round_acceptance(
        self,
        state: AnalysisState,
        round_result=None,
        *,
        gate_context: Optional[Dict[str, Any]] = None,
    ) -> Optional[GateDecision]:
        if round_result is None and state.round_results:
            round_result = state.round_results[-1]
        summary = str(getattr(round_result, "pi_summary", "") or "")[:2000]
        new_findings = bool(
            getattr(round_result, "new_findings", False)
        )
        findings = []
        for name in (
            "bioinformatics_findings",
            "pathology_findings",
            "literature_findings",
        ):
            values = getattr(round_result, name, None) or []
            findings.append((name, list(values)[:20]))
        from ...workflow.direction_coverage import (
            active_batch_has_unattempted_directions,
            active_batch_incomplete,
            direction_coverage_status,
        )

        try:
            coverage = direction_coverage_status(state)
            coverage_text = (
                f"selected={len(coverage.selected_keys)} "
                f"completed={len(coverage.completed_keys)} "
                f"missing={len(coverage.missing_keys)} "
                f"active_incomplete={active_batch_incomplete(state)} "
                f"unattempted={active_batch_has_unattempted_directions(state)}"
            )
        except Exception:
            coverage_text = "coverage unavailable"
        evidence = "\n".join([
            f"Round: {getattr(round_result, 'round_number', state.current_round)}",
            f"Summary: {summary}",
            f"New findings: {new_findings}",
            "Findings: " + json.dumps(
                [(name, [str(item)[:500] for item in values]) for name, values in findings],
                ensure_ascii=False,
            )[:10000],
            "Next steps: " + json.dumps(
                [str(item)[:300] for item in (
                    getattr(round_result, "next_steps", None) or []
                )[:20]],
                ensure_ascii=False,
            ),
            f"Coverage: {coverage_text}",
            f"Current/max rounds: {state.current_round}/{state.max_rounds}",
            f"Pending input/files: {bool(state.pending_human_input or state.pending_uploaded_files)}",
        ])
        return await self._gate_policy_decision(
            state, "round_acceptance", evidence, gate_context=gate_context,
        )

    async def interpret_escalation_answer(
        self,
        state: AnalysisState,
        escalation,
        text: str,
        *,
        gate_context: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        question = escalation.question
        mandate = (
            escalation.mandate_snapshot
            or getattr(state, "research_mandate", None)
        )
        prompt = f"""{render_gate_context(state, escalation.gate or '', mandate=mandate, gate_context=gate_context)}

## Open question
{question.text}
Why: {question.why_asking}
Options:
{json.dumps([{"index": i, "label": o.label, "action": o.action} for i, o in enumerate(question.options)], ensure_ascii=False)}

## PI free-text answer
{str(text or '')[:3000]}

Interpret the answer as exactly one option_index, one action object, or one
follow-up question. Do not invent a scientific choice. Return JSON:
{{"option_index": int|null, "action": object|null, "followup_question": string|null}}
"""
        response = await self.chat(prompt, temperature=0.1)
        data = self._safe_parse_json(response, default={})
        if not isinstance(data, dict) or not data:
            return None
        return data
