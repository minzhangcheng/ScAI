"""PI planning phases."""
from __future__ import annotations

import asyncio
import uuid

from ...services.gate_decisions import (
    ensure_gate_context,
    gate_decision_id,
    mark_gate_context,
    record_gate_decision,
)


def bind_facade(facade) -> None:
    globals().update(
        {name: value for name, value in vars(facade).items() if not name.startswith("__")}
    )


async def persist_species_prompt(workflow, analysis_state) -> None:
    """Write the frozen species prompt before it is published.

    A prompt that only exists in memory cannot be re-asked after a restart;
    saving it (including the attempt number) before the state sync is what
    makes cold recovery re-present the user's original question instead of
    running inference again.
    """
    from ..agent_nodes.text_plan_batch import persist_review_state

    if not await persist_review_state(workflow, analysis_state):
        raise RuntimeError("Species prompt could not be persisted before publishing.")


def pending_pi_species_prompt(analysis_state):
    """The same-round ``pi_inference`` prompt still bound to this state."""
    info = getattr(analysis_state, "species_input_info", None)
    if not isinstance(info, dict) or info.get("source") != "pi_inference":
        return None
    if int(info.get("round", 0) or 0) != int(
        getattr(analysis_state, "current_round", 0) or 0
    ):
        return None
    return dict(info)


def _co_pi_decision_id(
    analysis_state, gate: str, action: dict, *, round_number: int, stage: str,
) -> str:
    """Reuse the audit id for the same applied payload; never overwrite a
    contradictory row after a retry selected something different."""
    retained = gate_decision_id(analysis_state, gate, "co_pi")
    existing = next(
        (
            record for record in analysis_state.gate_decision_records
            if record.id == retained
        ),
        None,
    )
    if existing is None:
        return retained
    same_decision = (
        existing.gate == gate
        and existing.actor == "co_pi"
        and existing.round_number == int(round_number)
        and existing.stage == str(stage)
        and existing.action == action
    )
    if same_decision:
        return retained
    replacement = uuid.uuid4().hex
    mark_gate_context(
        analysis_state, gate, decision_id=replacement, slot="co_pi",
    )
    return replacement


def _record_selected_directions(analysis_state, rec, gate: str, *, finalize: bool = False):
    """Write the co-PI selection against the originating gate instance."""
    context = ensure_gate_context(
        analysis_state,
        gate,
        round_number=rec.round_number,
        stage=rec.phase,
    )
    action = {
        "pi_selected": [dict(item) for item in rec.pi_selected],
    }
    if finalize:
        action["finalize"] = True
    decision_id = rec.decision_id or _co_pi_decision_id(
        analysis_state,
        gate,
        action,
        round_number=rec.round_number,
        stage=rec.phase,
    )
    record = record_gate_decision(
        analysis_state,
        gate=gate,
        actor="co_pi",
        action=action,
        round_number=rec.round_number,
        stage=rec.phase,
        delegated_by=context.get("delegated_by"),
        snapshot_id=context.get("snapshot_id"),
        decision_id=decision_id,
    )
    rec.decision_id = record.id
    mark_gate_context(
        analysis_state,
        gate,
        terminal_recorded=True,
        decision_id=record.id,
        slot="co_pi",
    )
    return record

async def start_pi_planning(self, state):
    analysis_state = state["analysis_state"]

    skip = await self._require_core_agent(state, "pi", "pi_planning")
    if skip is not None:
        return skip

    human_guidance = state.get("human_guidance")
    adjusted_instructions = state.get("adjusted_instructions")

    if approved_plan_matches_current_context(analysis_state):
        logger.info("[%s] Plan already approved for current context, skipping re-planning", self.session_id)
        plan = analysis_state.current_plan
        state["plan_approved"] = True
        state["planning_stage"] = plan.stage
        state["planning_result"] = {
            "plan": plan.model_dump(mode="json"),
            "dialogue": [],
        }
        return state
    elif analysis_state.current_plan and analysis_state.current_plan.status == "approved":
        logger.info("[%s] Approved plan is stale for current context; regenerating", self.session_id)
        analysis_state.current_plan = None

    # ── Species inference (Round 1 only) ─────────────────────────────
    if analysis_state.current_round == 1 and not analysis_state.species:
        # A restored prompt is the original question, not a new inference.
        # Re-running infer_species could produce a high-confidence answer and
        # silently skip the question the user was already asked.
        pending_prompt = pending_pi_species_prompt(analysis_state)
        if pending_prompt is not None:
            inference = {
                "confidence": pending_prompt.get("confidence", "low"),
                "suggestions": list(pending_prompt.get("suggestions") or []),
                "reasoning": pending_prompt.get("context", ""),
            }
            start_attempt = max(
                0, int(pending_prompt.get("attempt", 1) or 1) - 1,
            )
        else:
            await self._send_message(
                "status", "Inferring species from project information...",
                AgentType.PI,
            )

            inference = await self.pi_agent.infer_species(analysis_state)
            start_attempt = 0

            if inference.get("confidence") == "high" and inference.get("species"):
                analysis_state.species = inference["species"]
                analysis_state.species_resolved = True
                await self._send_message(
                    "status",
                    f"Species inferred: {inference['species']} ({inference.get('reasoning', '')})",
                    AgentType.PI,
                )
                await self._send_state_sync(analysis_state, StateSyncChangeType.SPECIES_RESOLVED.value)

        if not analysis_state.species:
            # Low confidence or failure — HITL loop (max 3 iterations)
            original_status = analysis_state.status
            try:
                attempt = start_attempt
                while attempt < MAX_SPECIES_INFERENCE_ATTEMPTS:
                    existing = pending_pi_species_prompt(analysis_state)
                    if (
                        existing is not None
                        and int(
                            existing.get("attempt", attempt + 1)
                            or (attempt + 1)
                        ) == attempt + 1
                    ):
                        # Frozen prompt: keep the exact source, candidates,
                        # context, prompt id and attempt number.
                        prompt = existing
                    else:
                        prompt = {
                            "prompt_id": uuid.uuid4().hex,
                            "source": "pi_inference",
                            "suggestions": list(inference.get("suggestions") or []),
                            "context": inference.get(
                                "reasoning",
                                "Unable to determine species automatically",
                            ),
                            "confidence": inference.get("confidence"),
                            "round": int(
                                getattr(analysis_state, "current_round", 0) or 0
                            ),
                            "attempt": attempt + 1,
                            "max_attempts": MAX_SPECIES_INFERENCE_ATTEMPTS,
                        }
                    analysis_state.species_input_info = prompt
                    self._species_prompt_id = str(prompt.get("prompt_id") or "")
                    self._species_event.clear()
                    self._species_user_response = None
                    self._species_user_action = "submit"

                    if prompt.get("answered"):
                        # The answer was saved but the process stopped before
                        # this consumer applied it.  Consume it exactly once.
                        self._species_user_response = str(
                            prompt.get("answer_input") or ""
                        )
                        self._species_user_action = str(
                            prompt.get("answer_action") or "submit"
                        )
                        signaled = True
                    else:
                        analysis_state.wait_input_reason = WaitInputReason.SPECIES_INPUT.value
                        self._set_status(analysis_state, TaskStatus.WAITING_SPECIES_INPUT)
                        await persist_species_prompt(
                            self, analysis_state,
                        )
                        await self._send_state_sync(
                            analysis_state, StateSyncChangeType.SPECIES_INPUT.value,
                        )

                        from ...services.run_budget import (
                            park as budget_park, resume as budget_resume,
                        )

                        species_wait_owner = (
                            f"{int(getattr(analysis_state, 'current_round', 0) or 0)}:"
                            f"{attempt}"
                        )
                        budget_park(
                            analysis_state, "species_input", species_wait_owner,
                        )
                        try:
                            signaled = await wait_with_skip_time(
                                self._species_event,
                                -1,
                                self.session_id,
                                "species_input",
                            )
                        finally:
                            budget_resume(
                                analysis_state, "species_input",
                                species_wait_owner,
                            )

                    # The route persists the accepted answer into the frozen
                    # prompt before waking this event; read it back so a cold
                    # consumer sees the same decision.
                    prompt = dict(
                        analysis_state.species_input_info or prompt
                    )
                    if not signaled:
                        suggestions = list(
                            prompt.get("suggestions")
                            or inference.get("suggestions")
                            or []
                        )
                        if suggestions:
                            analysis_state.species = suggestions[0]
                            analysis_state.species_resolved = True
                            await self._send_message(
                                "status",
                                f"Species auto-selected: {suggestions[0]} (timeout)",
                                AgentType.PI,
                            )
                        break

                    action = (
                        getattr(self, "_species_user_action", None)
                        or prompt.get("answer_action")
                        or "submit"
                    )
                    user_input = (
                        self._species_user_response
                        if self._species_user_response is not None
                        else prompt.get("answer_input", "")
                    ) or ""
                    analysis_state.wait_input_reason = None
                    self._set_status(analysis_state, original_status)

                    if action == "skip":
                        suggestions = list(
                            prompt.get("suggestions")
                            or inference.get("suggestions")
                            or []
                        )
                        analysis_state.species_input_info = None
                        await self._send_state_sync(
                            analysis_state, "species_input_received",
                        )
                        if suggestions:
                            analysis_state.species = suggestions[0]
                            analysis_state.species_resolved = True
                            await self._send_message(
                                "status",
                                f"Species auto-selected: {suggestions[0]} "
                                "(user skipped; using default candidate)",
                                AgentType.PI,
                            )
                        else:
                            await self._send_message(
                                "status",
                                "Species left unresolved (user skipped).",
                                AgentType.PI,
                            )
                        break

                    analysis_state.species_input_info = None
                    await self._send_state_sync(
                        analysis_state,
                        "species_input_received",
                    )
                    inference = await self.pi_agent.infer_species_from_hint(
                        analysis_state, user_input,
                    )

                    if inference.get("confidence") == "high" and inference.get("species"):
                        analysis_state.species = inference["species"]
                        analysis_state.species_resolved = True
                        await self._send_message(
                            "status",
                            f"Species confirmed: {inference['species']}",
                            AgentType.PI,
                        )
                        break
                    attempt += 1
                else:
                    suggestions = list(inference.get("suggestions") or [])
                    if suggestions:
                        analysis_state.species = suggestions[0]
                        analysis_state.species_resolved = True
                        await self._send_message(
                            "status",
                            f"Species set to {suggestions[0]} (max attempts reached)",
                            AgentType.PI,
                        )

                analysis_state.species_input_info = None
                analysis_state.wait_input_reason = None
                self._set_status(analysis_state, original_status)
                if analysis_state.species_resolved:
                    await self._send_state_sync(analysis_state, StateSyncChangeType.SPECIES_RESOLVED.value)
                else:
                    await self._send_state_sync(analysis_state, StateSyncChangeType.SPECIES_AUTO_SKIPPED.value)
                    await self._send_message(
                        "status",
                        "Species unresolved; later gene validation will attempt correction.",
                        AgentType.PI,
                    )
                    logger.info(
                        f"[{self.session_id}] Species not resolved after HITL — "
                        f"will rely on gene validation"
                    )
            except asyncio.CancelledError:
                # The saved question remains the recovery cursor if this worker exits.
                raise
            except Exception:
                analysis_state.species_input_info = None
                analysis_state.wait_input_reason = None
                if analysis_state.status != TaskStatus.PAUSED:
                    self._set_status(analysis_state, original_status)
                raise

    return {
        "_continue": True,
        "analysis_state": analysis_state,
        "human_guidance": human_guidance,
        "adjusted_instructions": adjusted_instructions,
    }

async def prepare_pi_planning(self, ctx, state):
    analysis_state = ctx["analysis_state"]
    human_guidance = ctx["human_guidance"]
    adjusted_instructions = ctx["adjusted_instructions"]
    # Reset plan-related state for new round
    analysis_state.current_plan = None
    state["plan_approved"] = False
    state["plan_revision_needed"] = False
    # Do NOT reset plan_revision_resume here — it's set by _user_review_gate
    # and must survive until _after_bioinformatics routing reads it
    if not state.get("plan_revision_resume"):
        state["plan_revision_resume"] = False
    state["planning_result"] = None
    state["user_plan_feedback"] = None

    # Reset PI message history at start of each round's planning phase.
    # Dynamic planning calls (plan_agent_tasks) will accumulate context
    # within this round via self.chat(), building a coherent chain of thought.
    self.pi_agent.reset_history()

    logger.info(f"[{self.session_id}] PI planning for round {analysis_state.current_round}")
    if human_guidance:
        logger.info(f"[{self.session_id}] Human guidance received: {human_guidance[:100]}...")

    await self._send_message("status", "PI is creating analysis plan...", AgentType.PI)

    # If we already have adjusted instructions from user input processing, use them
    # BUT: in innovation phase (round 2+), don't short-circuit direction selection —
    # treat adjusted_instructions as supplementary guidance alongside the direction
    if adjusted_instructions and analysis_state.current_round <= 1:
        await self._send_message(
            "message",
            f"Using adjusted instructions from user input:\n{json.dumps(adjusted_instructions, ensure_ascii=False, indent=2)}",
            AgentType.PI
        )
        return {
            **state,
            "pi_instructions": adjusted_instructions,
            "skip_nodes": [],
            "human_guidance_processed": True,
            "planning_stage": "stage1",
            "plan_approved": False,
        }

    ctx.update(
        adjusted_instructions=adjusted_instructions,
        human_guidance=human_guidance,
    )
    return ctx

def _selection_rationale(decision) -> str:
    if isinstance(decision, dict):
        return str(decision.get("selection_rationale") or "")
    return ""


def _decision_outcome(decision, selected_dirs, rationale: str) -> str:
    """Distinguish a scientific "none" from a malfunction, after the fact.

    Both leave pi_selected empty, and the report has to be able to tell them
    apart months later. The selector now returns this explicitly; reading it back
    out of the English rationale was one rewording away from being wrong.
    """
    if isinstance(decision, dict):
        outcome = str(decision.get("decision_outcome") or "")
        if outcome in {"selected", "none_selected", "tooling_failure"}:
            return outcome
    if selected_dirs:
        return "selected"
    return "tooling_failure" if "UNAVAILABLE" in (rationale or "") else "none_selected"


def _note_round_evidence(analysis_state, note: str) -> None:
    """Put a selection tooling failure where the final report will find it."""
    latest = analysis_state.get_latest_round() if analysis_state else None
    if latest is None or not note:
        return
    notes = list(getattr(latest, "evidence_notes", []) or [])
    if note not in notes:
        notes.append(note)
        latest.evidence_notes = notes


async def _apply_round1_direction_selection(node, analysis_state, selected_dirs):
    """Install the Round-1 PI direction choice, including choosing none.

    Returns (instructions, skip_nodes). An empty selection is a real outcome, not
    a failure: it means nothing in Round 1 was worth an innovation round, and the
    run finalizes on what it has -- the same route the integration gate takes.
    Inventing a "Continue analysis" placeholder here would send a whole round
    after a direction nobody selected.
    """
    if not selected_dirs:
        logger.info(
            f"[{node.session_id}] PI selected 0 directions; finalizing on Round 1"
        )
        analysis_state.final_report_requested = True
        analysis_state.user_chosen_direction = None
        analysis_state.pending_integration = False
        return (
            {
                "pathology_tasks": [],
                "bioinformatics_tasks": [],
                "biochemistry_tasks": [],
                "literature_topics": [],
            },
            ["pathology_analysis", "biochemistry_analysis", "literature_research"],
        )

    analysis_state.user_chosen_directions = selected_dirs
    analysis_state.active_direction_batch = list(selected_dirs)
    analysis_state.pending_integration = False
    first_dir = selected_dirs[0]
    analysis_state.directions_queue = selected_dirs[1:] if len(selected_dirs) > 1 else []
    analysis_state.max_rounds = len(selected_dirs) + 1  # Round 1 + N direction rounds
    dir_text = first_dir.get("direction", "")
    instructions = await node.pi_agent.innovation_instruction(
        analysis_state, dir_text, notes=first_dir.get("notes", "")
    )
    analysis_state.current_round_direction = dir_text
    analysis_state.user_chosen_direction = None
    return instructions, []


async def build_pi_instructions(self, ctx, state):
    analysis_state = ctx["analysis_state"]
    adjusted_instructions = ctx["adjusted_instructions"]
    human_guidance = ctx["human_guidance"]
    # Normal planning without pre-processed instructions
    skip_nodes = []  # Empty for round 1; populated for round 2+
    if analysis_state.current_round == 1:
        # Round 1: Exploration phase — unbiased comprehensive exploration
        instructions = await self.pi_agent.initial_exploration_instruction(
            analysis_state,
            analysis_state.initial_instruction
        )
    else:
        # Round 2+: advance to INNOVATION only if exploration produced a report;
        # otherwise stay in EXPLORATION so the user can retry stage 1.
        resolved = resolve_round_phase(
            current_round=analysis_state.current_round,
            current_phase=analysis_state.analysis_phase.value,
            has_exploration_report=analysis_state.exploration_report is not None,
        )
        analysis_state.analysis_phase = (
            AnalysisPhase.INNOVATION if resolved == "innovation" else AnalysisPhase.EXPLORATION
        )

        if resolved == "exploration":
            # Retry stage 1: re-run the exploration instruction, no direction selection.
            instructions = await self.pi_agent.initial_exploration_instruction(
                analysis_state, analysis_state.initial_instruction
            )
        else:
            # Check directions_queue first (multi-direction mode), then single direction
            user_direction = analysis_state.user_chosen_direction
            if analysis_state.directions_queue:
                # Multi-direction mode: peek first, pop only on success
                current_dir = analysis_state.directions_queue[0]
                dir_text = current_dir.get("direction", "")
                dir_notes = current_dir.get("notes", "")
                logger.info(f"[{self.session_id}] Innovation phase: direction from queue → {dir_text[:100]} (remaining: {len(analysis_state.directions_queue) - 1})")
                # Set current direction immediately so retry has correct context
                analysis_state.current_round_direction = dir_text
                try:
                    instructions = await self.pi_agent.innovation_instruction(
                        analysis_state, dir_text, notes=dir_notes
                    )
                except Exception as e:
                    # Direction stays in queue (never popped) — no re-insert needed
                    analysis_state.current_round_direction = ""
                    logger.exception(f"[{self.session_id}] innovation_instruction failed, direction stays in queue")
                    raise
                # P1-1: do NOT pop the queue here. The direction is committed
                # at the start of the NEXT round via _initialize_round, only if
                # this round completes successfully (LangGraph checkpoint confirms).
                # current_round_direction (set above) is the in-flight marker.
                # Clear single direction field
                analysis_state.user_chosen_direction = None
            elif user_direction and user_direction not in ("", PI_DECIDE_SIGNAL):
                logger.info(f"[{self.session_id}] Innovation phase: user-directed → {user_direction[:100]}")
                instructions = await self.pi_agent.innovation_instruction(
                    analysis_state, user_direction
                )
                # Preserve direction for bio agent phase_instruction and synthesis prompt
                analysis_state.current_round_direction = user_direction
                # Consume the direction to avoid reusing in next round
                analysis_state.user_chosen_direction = None
            elif user_direction == PI_DECIDE_SIGNAL or (not user_direction and analysis_state.current_round == 2):
                # Distinguish integration-gate PI_DECIDE from Round-1 PI_DECIDE.
                # At this point, _wait_for_user_input has already switched phase to
                # INNOVATION, so we use integration_cycle > 0 as the signal that
                # this PI_DECIDE came from the integration gate.
                is_integration_decide = getattr(analysis_state, 'integration_cycle', 0) > 0

                if is_integration_decide:
                    # Integration gate auto-skip: PI selects from integration candidates
                    logger.info(f"[{self.session_id}] Integration gate: PI selecting directions")
                    selection_decision = await self.pi_agent.select_integration_directions(
                        analysis_state,
                        analysis_state.integration_gate_candidates,
                        analysis_state.multi_direction_correlation or "",
                    )
                    selected_dirs, deferred_dirs = _selected_directions_within_budget(
                        selection_decision, analysis_state
                    )

                    # Close or create the integration pi_decide record.
                    # IMPORTANT: Do NOT use populate_direction_record_from_state here!
                    # At this point analysis_phase is INNOVATION (switched by
                    # _wait_for_user_input / interaction.py), so populate_* would
                    # read exploration_report candidates instead of integration gate
                    # candidates. Direct assignment from gate fields is correct.
                    _rec = find_open_integration_record(analysis_state)
                    if _rec is not None:
                        _rec.candidates = list(analysis_state.integration_gate_candidates)
                        _rec.literature_evidence = list(analysis_state.integration_gate_literature_evidence)
                    else:
                        _rec = get_or_open_direction_record(
                            analysis_state,
                            round_number=analysis_state.current_round - 1,
                            phase="integration",
                            integration_cycle=analysis_state.integration_cycle,
                        )
                        _rec.candidates = list(analysis_state.integration_gate_candidates)
                        _rec.literature_evidence = list(analysis_state.integration_gate_literature_evidence)
                        _rec.let_pi_decide = True
                    _rec.pi_selected = [
                        {"direction": d.get("direction", ""), "notes": d.get("notes", "")}
                        for d in selected_dirs
                    ]
                    _rec.event_type = "pi_decide"
                    _rec.declined = _declined_directions(selection_decision)
                    _rec.selection_rationale = note_deferred_directions(
                        _selection_rationale(selection_decision),
                        deferred_dirs,
                        _direction_budget(analysis_state),
                    )
                    _rec.decision_outcome = _decision_outcome(
                        selection_decision, selected_dirs, _rec.selection_rationale
                    )
                    if _rec.decision_outcome == "tooling_failure":
                        _note_round_evidence(analysis_state, _rec.selection_rationale)
                    _record_selected_directions(
                        analysis_state,
                        _rec,
                        "integration",
                        finalize=not selected_dirs,
                    )

                    # Clear gate state now that PI has decided
                    analysis_state.integration_gate_candidates = []
                    analysis_state.integration_gate_literature_evidence = []

                    if not selected_dirs:
                        # PI chose 0 directions → proceed to final report
                        logger.info(f"[{self.session_id}] PI selected 0 integration directions; finalizing")
                        analysis_state.final_report_requested = True
                        analysis_state.user_chosen_direction = None
                        # Return minimal instructions; routing will short-circuit
                        # to generate_final_report via _after_pi_planning.
                        instructions = {
                            "pathology_tasks": [],
                            "bioinformatics_tasks": [],
                            "biochemistry_tasks": [],
                            "literature_topics": [],
                        }
                        skip_nodes = ["pathology_analysis", "biochemistry_analysis", "literature_research"]
                    else:
                        # Set up multi-direction queue
                        analysis_state.user_chosen_directions = selected_dirs
                        analysis_state.active_direction_batch = list(selected_dirs)
                        analysis_state.pending_integration = False
                        first_dir = selected_dirs[0]
                        analysis_state.directions_queue = selected_dirs[1:] if len(selected_dirs) > 1 else []
                        analysis_state.max_rounds = analysis_state.current_round + len(selected_dirs)
                        dir_text = first_dir.get("direction", "")
                        dir_notes = first_dir.get("notes", "")
                        instructions = await self.pi_agent.innovation_instruction(
                            analysis_state, dir_text, notes=dir_notes
                        )
                        analysis_state.current_round_direction = dir_text
                        analysis_state.user_chosen_direction = None
                        skip_nodes = []
                else:
                    # Round 1 direction selection (exploration gate PI_DECIDE)
                    logger.info(f"[{self.session_id}] Innovation phase: PI selecting best directions")
                    selection_decision = await self.pi_agent.select_best_directions(analysis_state)
                    selected_dirs, deferred_dirs = _selected_directions_within_budget(
                        selection_decision, analysis_state
                    )
                    rec = find_open_pi_decide_record(analysis_state)
                    if rec is None:
                        rec = get_or_open_direction_record(
                            analysis_state, round_number=analysis_state.current_round - 1,
                            phase="exploration",
                        )
                    if analysis_state.exploration_report:
                        rec.candidates = list(analysis_state.exploration_report.research_direction_candidates)
                        rec.literature_evidence = list(analysis_state.exploration_report.direction_literature_evidence)
                    rec.let_pi_decide = True
                    rec.pi_selected = [
                        {"direction": d.get("direction", ""), "notes": d.get("notes", "")}
                        for d in selected_dirs
                    ]
                    rec.event_type = "pi_decide"
                    rec.declined = _declined_directions(selection_decision)
                    rec.selection_rationale = note_deferred_directions(
                        _selection_rationale(selection_decision),
                        deferred_dirs,
                        _direction_budget(analysis_state),
                    )
                    rec.decision_outcome = _decision_outcome(
                        selection_decision, selected_dirs, rec.selection_rationale
                    )
                    if rec.decision_outcome == "tooling_failure":
                        _note_round_evidence(analysis_state, rec.selection_rationale)
                    _record_selected_directions(
                        analysis_state, rec, "direction",
                    )
                    if analysis_state.exploration_report and isinstance(selection_decision, dict):
                        # What the gate committed, not what the model asked for:
                        # this summary is copied verbatim into the snapshot gate
                        # capsule, so a restored session would otherwise show
                        # directions the cap had already held back.
                        analysis_state.exploration_report.direction_selection_summary = {
                            **selection_decision,
                            "selected_directions": list(selected_dirs),
                            "deferred_directions": list(deferred_dirs),
                        }
                    instructions, skip_nodes = await _apply_round1_direction_selection(
                        self, analysis_state, selected_dirs
                    )
            else:
                # Subsequent innovation rounds (3+): use previous round's next_steps
                last_round = analysis_state.get_latest_round()
                instructions = {
                    "pathology_tasks": [],
                    "bioinformatics_tasks": [],
                    "biochemistry_tasks": [],
                    "literature_topics": []
                }

                # Extract tasks for each agent
                prefix_map = {
                    "[Pathology]": "pathology_tasks",
                    "[Bioinformatics]": "bioinformatics_tasks",
                    "[Biochemistry]": "biochemistry_tasks",
                    "[Literature]": "literature_topics",
                }
                for step in (last_round.next_steps if last_round else []):
                    for prefix, key in prefix_map.items():
                        if step.startswith(prefix):
                            instructions[key].append(step.split("] ", 1)[1].strip() if "] " in step else step[len(prefix):].strip())
                            break

                # Add overview for round 3+ so PI dynamic planning has strategic context
                if last_round:
                    summary = last_round.pi_summary or "Continue analysis based on previous round findings."
                    instructions["overview"] = summary[:500]

            last_round = analysis_state.get_latest_round()

            # Fallback: if prefix matching extracted no tasks at all
            all_empty = not any([
                instructions["pathology_tasks"],
                instructions["bioinformatics_tasks"],
                instructions["biochemistry_tasks"],
                instructions["literature_topics"]
            ])
            if all_empty and last_round:
                if last_round.next_steps:
                    # First fallback: assign unprefixed next_steps to bioinformatics
                    instructions["bioinformatics_tasks"] = last_round.next_steps
                    logger.warning(
                        f"[{self.session_id}] No prefixed tasks found in next_steps, "
                        f"falling back to bioinformatics-only with raw next_steps"
                    )
                elif last_round.pi_summary:
                    # Second fallback: use PI summary
                    fallback_context = last_round.pi_summary[:500]
                    fallback = f"Continue analysis based on previous round findings. Context: {fallback_context}"
                    instructions["bioinformatics_tasks"] = [fallback]
                    instructions["literature_topics"] = [f"Literature search related to: {fallback_context[:200]}"]
                    logger.warning(
                        f"[{self.session_id}] No next_steps available, "
                        f"using PI summary as fallback for bioinformatics and literature"
                    )

            # Build skip_nodes from PI's agent activation decision
            agents_to_activate = set(last_round.agents_for_next_round) if last_round else set()
            reanalysis_agents = set(last_round.reanalysis_agents) if last_round else set()
            agents_to_activate.add("bioinformatics")  # Always activate bioinformatics

            # Default disable logic (from round 2 onwards): skip pathology/biochemistry if no new data
            if analysis_state.current_round >= 2:
                new_pathology_files = [f for f in state.get("new_data_files", []) if f.get("section") == "pathology"]
                new_biochemistry_files = [f for f in state.get("new_data_files", []) if f.get("section") == "biochemistry"]

                # Pathology: default disabled unless new data or PI explicitly requests reanalysis
                if not new_pathology_files and "pathology" not in reanalysis_agents:
                    agents_to_activate.discard("pathology")
                    logger.info(f"[{self.session_id}] Default disabling pathology: no new data and no reanalysis request")

                # Biochemistry: default disabled unless new data or PI explicitly requests reanalysis
                if not new_biochemistry_files and "biochemistry" not in reanalysis_agents:
                    agents_to_activate.discard("biochemistry")
                    logger.info(f"[{self.session_id}] Default disabling biochemistry: no new data and no reanalysis request")

            # Reconcile: if prefix parsing found tasks for an agent, ensure it's activated
            task_to_agent = {
                "pathology_tasks": "pathology",
                "bioinformatics_tasks": "bioinformatics",
                "biochemistry_tasks": "biochemistry",
                "literature_topics": "literature",
            }
            for task_key, agent_key in task_to_agent.items():
                if instructions.get(task_key) and agent_key not in agents_to_activate:
                    agents_to_activate.add(agent_key)
                    logger.info(
                        f"[{self.session_id}] Auto-activated {agent_key}: "
                        f"has tasks but was not in agents_for_next_round"
                    )

            skip_nodes = []
            agent_node_map = {
                "pathology": "pathology_analysis",
                "biochemistry": "biochemistry_analysis",
                "literature": "literature_research",
            }
            for agent_key, node_name in agent_node_map.items():
                if agent_key not in agents_to_activate:
                    skip_nodes.append(node_name)

            if skip_nodes:
                activated = [k for k in agent_node_map if k in agents_to_activate]
                logger.info(
                    f"[{self.session_id}] Round {analysis_state.current_round}: "
                    f"PI activated agents: bioinformatics + {activated}, "
                    f"skipping: {skip_nodes}"
                )

    ctx.update(instructions=instructions, skip_nodes=skip_nodes)

async def finalize_pi_planning(self, ctx, state):
    analysis_state = ctx["analysis_state"]
    adjusted_instructions = ctx["adjusted_instructions"]
    human_guidance = ctx["human_guidance"]
    instructions = ctx["instructions"]
    skip_nodes = ctx["skip_nodes"]
    # In innovation phase, merge adjusted_instructions as supplementary human guidance
    # (not replacing direction-based planning, but augmenting it)
    if adjusted_instructions and analysis_state.current_round > 1:
        for key in ("bioinformatics_tasks", "pathology_tasks", "biochemistry_tasks", "literature_topics"):
            extra = adjusted_instructions.get(key, [])
            if extra:
                existing = instructions.get(key, [])
                instructions[key] = _normalize_tasks(existing) + [f"[User guidance] {t}" for t in _normalize_tasks(extra)]
        logger.info(f"[{self.session_id}] Merged adjusted_instructions into innovation planning")

    await self._send_message(
        "message",
        json.dumps(instructions, ensure_ascii=False, indent=2),
        AgentType.PI
    )

    # Determine planning stage based on round and phase
    if analysis_state.analysis_phase == AnalysisPhase.EXPLORATION:
        state["planning_stage"] = "stage1"
    else:
        state["planning_stage"] = "full"

    return {
        **state,
        "pi_instructions": instructions,
        "skip_nodes": skip_nodes,
        "human_guidance_processed": True,
    }


async def run_pi_planning(self, state):
    from ..gate_recovery import bind_cold_gate_state
    state = bind_cold_gate_state(self, state, "pi_planning")
    ctx = await start_pi_planning(self, state)
    if "_continue" not in ctx:
        return ctx
    ctx = await prepare_pi_planning(self, ctx, state)
    if "_continue" not in ctx:
        return ctx
    await build_pi_instructions(self, ctx, state)
    return await finalize_pi_planning(self, ctx, state)
