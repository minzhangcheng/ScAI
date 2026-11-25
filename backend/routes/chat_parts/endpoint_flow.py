"""Phases for chat_with_pi."""
from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Dict

from fastapi import File, Form, HTTPException

from backend.services.session_save_receipt import require_session_write
from backend.constants import NO_OUTPUT_TOKEN_CAP
from .attachments import resolve_figure_references
from .source_selection import ChatSourceSelectionError

logger = logging.getLogger(__name__)

_OWNED_NAMES = frozenset({"chat_with_pi"})

def bind_facade(facade) -> None:
    globals().update({name: value for name, value in vars(facade).items() if not name.startswith("__") and name not in _OWNED_NAMES})


def _chat_history_content(message: dict) -> str:
    """Project returned figures and unfinished work into text-only LLM history."""
    content = message.get("content") or ""
    if message.get("role") != "assistant":
        return content
    figures = message.get("figures") or []
    review_ids = message.get("chat_review_ids") or []
    status_keys = (
        "pending_figures", "delegation_active", "execution_incomplete", "cancelled",
    )
    if not figures and not review_ids and not any(
        message.get(key) for key in status_keys
    ):
        return content

    metadata = {key: message[key] for key in status_keys if key in message}
    if review_ids:
        metadata["chat_review_ids"] = review_ids
    if figures:
        metadata["returned_figure_count"] = len(figures)
        metadata["returned_figures"] = [
            {key: str(figure[key])[:200] for key in (
                "name", "artifact_id", "figure_role", "review_status",
            ) if figure.get(key) is not None}
            for figure in figures[:20] if isinstance(figure, dict)
        ]
        if len(figures) > 20:
            metadata["omitted_figure_count"] = len(figures) - 20
    return (
        content + "\n\nRecorded prior assistant response metadata "
        "(historical context, not a request to repeat work):\n"
        + json.dumps(metadata, ensure_ascii=False)
    )


def _chat_answer_result(
    state,
    *,
    user_message_id: str,
    escalation_id: str,
    content: str,
    answer_status: str,
) -> Dict:
    """Append or reuse one idempotent assistant echo for an escalation answer."""
    existing = next(
        (
            message for message in reversed(state.chat_messages or [])
            if message.get("role") == "assistant"
            and message.get("reply_to") == user_message_id
        ),
        None,
    )
    if existing is not None:
        return existing
    assistant = {
        "id": f"escalation-answer-{user_message_id}",
        "role": "assistant",
        "content": content,
        "timestamp": datetime.now().isoformat(),
        "reply_to": user_message_id,
        "escalation_id": escalation_id,
        "answer_status": answer_status,
    }
    state.chat_messages.append(assistant)
    return assistant


async def _preflight_chat_escalation(
    *,
    request: Request,
    session_id: str,
    user_id: str,
    message: str,
    user_message_id: str,
    target_agents: str,
    files_present: bool,
    followup_id: str,
) -> Dict | None:
    """Answer an open escalation before ordinary chat interpretation.

    The canonical ``answer_escalation`` route remains the only interpreter and
    decision writer. This preflight owns only durable chat intent/echo.
    """
    from backend.routes import interaction
    from backend.models.api_requests import EscalationAnswerRequest
    from backend.state import get_session_lock
    from backend.services.session_store import async_save_session
    from backend.utils.auth import require_session_ownership

    text = " ".join(str(message or "").split())
    try:
        targets = json.loads(target_agents or "[]")
    except (TypeError, json.JSONDecodeError):
        targets = None
    has_target = isinstance(targets, list) and bool(targets)
    if not text and not (files_present or has_target or followup_id):
        return None
    digest = interaction.answer_digest(text)
    target_digest = interaction.answer_digest({
        "target_agents": targets if isinstance(targets, list) else [],
        "files_present": bool(files_present),
        "followup_id": str(followup_id or ""),
    })

    async with get_session_lock(session_id):
        state = await require_session_ownership(
            session_id=session_id, user_id=user_id,
        )
        existing = next(
            (
                item for item in (state.chat_messages or [])
                if str(item.get("id") or "") == user_message_id
                and item.get("role") == "user"
            ),
            None,
        )
        captured_id = (
            str((existing or {}).get("escalation_id") or "") or ""
        )
        if existing is not None and captured_id:
            if str(existing.get("answer_text_digest") or "") != digest:
                raise HTTPException(409, "conflicting chat answer text")
            captured_target = str(
                existing.get("answer_target_digest") or ""
            )
            if captured_target and captured_target != target_digest:
                raise HTTPException(409, "conflicting chat answer target")
            if not captured_target and (files_present or has_target or followup_id):
                raise HTTPException(409, "conflicting chat answer target")
            row = next(
                (item for item in state.escalations if item.id == captured_id),
                None,
            )
            if row is None:
                raise HTTPException(409, "the captured decision no longer exists")
            explicit_retry = True
        else:
            row = next(
                (item for item in state.escalations if item.status == "open"),
                None,
            )
            explicit_retry = False
        if row is None:
            return None
        if row.status != "open" and not explicit_retry:
            return None

        # Files, agent targets and follow-up references are not answers. They
        # are preserved by the ordinary upload/message owner while the decision
        # stays open; ordinary chat/delegation must not run.
        if files_present or has_target or followup_id:
            if row.status == "open":
                content = (
                    "The pending decision is still open. Please answer it in the "
                    "decision panel or send a plain-text reply. Attachments and "
                    "agent targets are retained as chat content, not treated as "
                    "an answer."
                )
            else:
                content = (
                    "That decision is already closed. The attachments and agent "
                    "targets were retained as ordinary chat content; no new "
                    "decision was created."
                )
            return {
                "_chat_notice_only": True,
                "escalation_id": row.id,
                "message_id": user_message_id,
                "answer_text_digest": digest,
                "answer_target_digest": target_digest,
                "answer_status": "notice_only",
                "question_revision": int(row.question_revision or 0),
                "gate_instance_id": str(row.gate_instance_id or ""),
                "branch_id": str(
                    getattr(state, "restore_branch_id", None) or "main"
                ),
                "content": content,
            }

        if row.status != "open" and explicit_retry:
            # Canonical idempotence still applies to a retried same answer.
            if row.last_free_text_digest != digest:
                raise HTTPException(409, "conflicting answer")

        from backend.services.state_transaction import StateTransaction
        transaction = StateTransaction(state)
        try:
            if existing is None:
                state.chat_messages.append({
                    "id": user_message_id,
                    "role": "user",
                    "content": message,
                    "timestamp": datetime.now().isoformat(),
                    "files": [],
                    "escalation_id": row.id,
                    "answer_text_digest": digest,
                    "answer_target_digest": target_digest,
                    "answer_status": "pending",
                    "question_revision": int(row.question_revision or 0),
                    "gate_instance_id": str(row.gate_instance_id or ""),
                })
            else:
                existing["escalation_id"] = row.id
                existing["answer_text_digest"] = digest
                existing["answer_target_digest"] = target_digest
                existing["answer_status"] = "pending"
                if not explicit_retry:
                    existing["question_revision"] = int(
                        row.question_revision or 0
                    )
                    existing["gate_instance_id"] = str(
                        row.gate_instance_id or ""
                    )
            saved = await async_save_session(session_id, state, force=True)
            if saved is not True:
                raise HTTPException(503, "Could not persist the chat answer")
        except BaseException as exc:
            transaction.rollback(exc)
            raise
        escalation_id = row.id
        expected_revision = int(
            (existing or {}).get("question_revision")
            if explicit_retry and (existing or {}).get("question_revision") is not None
            else (row.question_revision or 0)
        )
        expected_gate = str(
            (existing or {}).get("gate_instance_id")
            if explicit_retry and existing and existing.get("gate_instance_id")
            else (row.gate_instance_id or "")
        )

    result = await interaction.answer_escalation(
        session_id,
        escalation_id,
        request,
        EscalationAnswerRequest(
            text=text,
            origin="user",
            expected_question_revision=expected_revision,
            expected_gate_instance_id=expected_gate or None,
        ),
    )
    payload = getattr(result, "data", None) or {}
    answer_status = str(payload.get("status") or "applied")
    if answer_status == "needs_followup":
        content = str(
            payload.get("followup_question")
            or "Please restate the decision using one of the listed options."
        )
    else:
        content = "Decision recorded."

    async with get_session_lock(session_id):
        state = await require_session_ownership(
            session_id=session_id, user_id=user_id,
        )
        for item in state.chat_messages or []:
            if str(item.get("id") or "") == user_message_id:
                item["answer_status"] = answer_status
                item["escalation_id"] = escalation_id
                break
        assistant = _chat_answer_result(
            state,
            user_message_id=user_message_id,
            escalation_id=escalation_id,
            content=content,
            answer_status=answer_status,
        )
        try:
            await require_session_write(async_save_session(session_id, state, force=True))
        except Exception:
            logger.warning("Chat escalation echo save failed", exc_info=True)
        return dict(assistant)


def _build_chat_system_prompt(context: str) -> str:
    return 'You are the PI (Principal Investigator) Agent of a biomedical research analysis system. You have access to the current analysis state and can help the user understand results, answer questions about the data, and provide scientific insights.\n\nCurrent Analysis Context:\n' + context + '\n\nInstructions:\n- The latest user message defines the current task and output scope. Earlier user requests and returned figures are historical context, not a backlog to execute again. A figure-only assistant response can have empty prose; use its recorded figure metadata when deciding what was already returned. Returned figures do not by themselves establish scientific validity or completion of other analyses; keep pending, cancelled, and incomplete status visible.\n- Delegate only work needed for the latest request, preserving its requested output count and existing data or annotation constraints. Do not merge an earlier task into this delegation unless the user explicitly asks to continue or revise it. If essential prerequisites require expanding the scope, explain the gap and propose a separate follow-up instead of silently adding work.\n- Answer the user\'s questions based on available analysis results\n- If relevant data exists in the analysis, reference it specifically\n- Be concise but thorough in scientific explanations\n- If you don\'t have enough information, say so clearly\n- You can suggest next steps or additional analyses if appropriate\n\nFIGURE DISPLAY RULES (CRITICAL — you MUST follow these):\nYou have a built-in figure rendering system. You MUST use it. NEVER provide Python/R code for the user to run. NEVER tell the user to \'run this code\'. The user CANNOT execute code — only you can display figures through these commands:\n\n1. To show an EXISTING figure from the analysis, write on its own line:\n   [[FIGURE:figure_name]]\n   Use exact names from the \'Available Figures\' list in the context above.\n   Example: [[FIGURE:umap_cell_types]]\n\n2. To CREATE a NEW figure that doesn\'t exist, write on its own line:\n   [[GENERATE_FIGURE:detailed description]]\n   The system will automatically generate and display the figure.\n   Include specific details: what plot type, which genes/clusters, colors, labels, etc.\n   Example: [[GENERATE_FIGURE:UMAP plot colored by cell_type annotation with legend on the right margin, using tab20 palette, title \'Cell Type Clusters\', frameon=False]]\n\nWhen the user asks to see, show, display, generate, or create any figure/plot/chart/image, you MUST use [[FIGURE:...]] or [[GENERATE_FIGURE:...]] — NEVER give code.\n\n- Always respond in English\n\nDELEGATION CAPABILITY:\nWhen the user\'s request requires running new computational analysis, processing new data, or using specialized agent capabilities beyond your own knowledge, you can delegate tasks to other agents. Available agents:\n- bioinformatics: Code execution, new plots, scRNA-seq analysis, clustering, DE analysis, trajectory\n- pathology: Pathology/histology image analysis or re-examination\n- biochemistry: Biochemistry data interpretation (Western blot, ELISA, etc.)\n- literature: Literature search, evidence gathering, Deep Research\n\nWhen delegation is needed, respond with ONLY a JSON block (no other text):\n{"delegation": true, "plan": "Brief description of what you will coordinate", "delegates": [\n  {"agent": "bioinformatics", "instruction": "Detailed task instruction with data paths and specifics", "priority": 1}\n], "synthesis_instruction": "How to summarize results for user"}\n\nDelegation rules:\n- Same priority number = parallel execution; lower number executes first\n- For simple questions answerable from existing results, respond normally (NO delegation)\n- For showing existing figures, use [[FIGURE:...]] (NO delegation)\n- Only delegate when NEW analysis, computation, or specialized processing is genuinely needed\n- Include specific data file paths and analysis requirements in the instruction field\n- For follow-up work, ask the bioinformatics agent to inspect existing kernel objects, annotations, embeddings, and saved results and reuse those matching the request. Do not assume every prior result survived restoration. Focus on the new task; missing prerequisites or conflicting sources should be reported to the PI before deciding to repeat preprocessing.\n'


async def chat_with_pi(
    request: Request,
    session_id: str,
    message: str = Form(...),
    target_agents: str = Form(default="[]"),
    file_groups: str = Form(default="[]"),
    file_samples: str = Form(default="[]"),
    file_types: str = Form(default="[]"),
    message_id: str = Form(default=""),
    files: List[UploadFile] = File(default=[]),
    followup_id: str = Form(default=""),
    branch_id: str = Form(default=""),
):
    """Chat with PI Agent using analysis context. Supports file uploads with per-file agent targeting."""
    from backend.utils.agent_llm import get_agent_llm_client

    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    state = await require_session_ownership(session_id=session_id, user_id=user_id)
    config = await resolve_config_for_user(user_id)

    if config is None:
        raise HTTPException(status_code=400, detail="No API key configured. Please configure your LLM API key in Settings before sending a message.")

    # Resolve report handoffs against the live session lineage before uploads,
    # message append, or any other durable mutation.  A handoff never changes
    # the runtime branch selected by the session.
    active_lineage = str(
        getattr(state, "restore_branch_id", None) or "main"
    ).strip() or "main"
    requested_followup_id = (
        followup_id.strip() if isinstance(followup_id, str) else ""
    )
    resolved_followup: Dict[str, Any] | None = None
    direction_context = ""
    handoff_branch_id = active_lineage
    if requested_followup_id:
        requested_branch_id = (
            branch_id.strip() if isinstance(branch_id, str) else active_lineage
        ) or active_lineage
        if requested_branch_id != active_lineage:
            raise HTTPException(
                status_code=400,
                detail="Chat follow-up branch does not match the active session branch",
            )
        resolved_followup = resolve_followup_reference(
            state,
            requested_followup_id,
            lineage_id=active_lineage,
        )
        if resolved_followup is None:
            raise HTTPException(
                status_code=400,
                detail="Chat follow-up reference is missing, stale, or not owned by this session branch",
            )
        direction_context = build_direction_projection_block(
            resolved_followup.get("source_context")
        )

    # Parse per-file metadata arrays
    def _parse_json_list(raw: str) -> list:
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, list) else []
        except (json.JSONDecodeError, TypeError):
            return []

    per_file_agents = _parse_json_list(target_agents)
    per_file_groups = _parse_json_list(file_groups)
    per_file_samples = _parse_json_list(file_samples)
    per_file_types = _parse_json_list(file_types)
    user_message_id = _new_chat_message_id(message_id)

    # An open decision owns a pure-text reply before ordinary chat/delegation.
    # Attachments/targets are preserved as chat intent and are not answers.
    escalation_echo = await _preflight_chat_escalation(
        request=request,
        session_id=session_id,
        user_id=user_id,
        message=message,
        user_message_id=user_message_id,
        target_agents=target_agents,
        files_present=bool(files),
        followup_id=requested_followup_id,
    )
    notice_only = bool(
        escalation_echo and escalation_echo.get("_chat_notice_only")
    )
    if escalation_echo is not None and not notice_only:
        return escalation_echo

    # --- Commit uploaded files and their state projection as one generation ---
    if files:
        saved_files, image_b64_list, data_file_contents = (
            await _commit_chat_uploads(
                session_id,
                state,
                files,
                per_file_agents=per_file_agents,
                per_file_groups=per_file_groups,
                per_file_samples=per_file_samples,
                per_file_types=per_file_types,
                message=message,
                message_id=user_message_id,
                followup_id=requested_followup_id,
                branch_id=handoff_branch_id,
            )
        )
    else:
        saved_files = []
        image_b64_list = []
        data_file_contents = []
        # Notice-only requests persist their own message under the current
        # session lock; appending to this pre-lock state would be stale.
        if not notice_only:
            user_message = {
                "id": user_message_id,
                "role": "user",
                "content": message,
                "timestamp": datetime.now().isoformat(),
                "files": [],
            }
            if requested_followup_id:
                user_message.update({
                    "followup_id": requested_followup_id,
                    "branch_id": handoff_branch_id,
                })
            state.chat_messages.append(user_message)

    if notice_only:
        from backend.state import get_session_lock
        from backend.services.state_transaction import StateTransaction

        async with get_session_lock(session_id):
            current_state = await require_session_ownership(
                session_id=session_id, user_id=user_id,
            )
            transaction = StateTransaction(current_state)
            try:
                escalation_id = escalation_echo["escalation_id"]
                row = next(
                    (item for item in current_state.escalations
                     if item.id == escalation_id),
                    None,
                )
                current_branch = str(
                    getattr(current_state, "restore_branch_id", None) or "main"
                )
                target_current = bool(
                    row is not None
                    and row.status == "open"
                    and current_branch
                    == str(escalation_echo.get("branch_id") or "main")
                    and int(row.question_revision or 0)
                    == int(escalation_echo.get("question_revision") or 0)
                    and str(row.gate_instance_id or "")
                    == str(escalation_echo.get("gate_instance_id") or "")
                )
                content = (
                    escalation_echo["content"]
                    if target_current else
                    "That decision changed or closed before this message was "
                    "saved. The attachments and agent targets were retained as "
                    "ordinary chat content; no answer intent was attached."
                )
                messages = current_state.chat_messages or []
                existing = next(
                    (
                        item for item in messages
                        if str(item.get("id") or "") == user_message_id
                        and item.get("role") == "user"
                    ),
                    None,
                )
                if existing is not None:
                    if (
                        existing.get("answer_text_digest")
                        and str(existing.get("answer_text_digest"))
                        != str(escalation_echo["answer_text_digest"])
                    ):
                        raise HTTPException(409, "conflicting chat message id")
                    user_message = existing
                else:
                    user_message = {
                        "id": user_message_id,
                        "role": "user",
                        "content": message,
                        "timestamp": datetime.now().isoformat(),
                        "files": list(saved_files),
                    }
                    if requested_followup_id:
                        user_message.update({
                            "followup_id": requested_followup_id,
                            "branch_id": handoff_branch_id,
                        })
                    messages.append(user_message)
                    current_state.chat_messages = messages
                if target_current:
                    user_message["escalation_id"] = escalation_id
                    user_message["answer_text_digest"] = escalation_echo[
                        "answer_text_digest"
                    ]
                    user_message["answer_target_digest"] = escalation_echo[
                        "answer_target_digest"
                    ]
                    user_message["answer_status"] = "notice_only"
                    user_message["question_revision"] = int(
                        escalation_echo.get("question_revision") or 0
                    )
                    user_message["gate_instance_id"] = str(
                        escalation_echo.get("gate_instance_id") or ""
                    )
                else:
                    user_message.pop("escalation_id", None)
                    user_message.pop("answer_target_digest", None)
                    user_message.pop("question_revision", None)
                    user_message.pop("gate_instance_id", None)
                    user_message["answer_status"] = "stale_notice"
                assistant = _chat_answer_result(
                    current_state,
                    user_message_id=user_message_id,
                    escalation_id=escalation_id if target_current else "",
                    content=content,
                    answer_status=(
                        "notice_only" if target_current else "stale_notice"
                    ),
                )
                saved = await async_save_session(
                    session_id, current_state, force=True,
                )
                if saved is not True:
                    raise HTTPException(503, "Could not persist the chat message")
            except BaseException as exc:
                transaction.rollback(exc)
                raise
            return dict(assistant)

    # --- Build context & prompt ---
    if direction_context:
        context, figure_inventory = _build_chat_context(state, direction_context)
    else:
        context, figure_inventory = _build_chat_context(state)
    _custom_models = state.custom_models or {}
    _custom_temps = state.custom_temperatures or {}
    pi_model = _custom_models.get(PI_AGENT_NAME) or getattr(config.models, f"{PI_AGENT_NAME}_model", "")
    pi_temp = _custom_temps.get(PI_AGENT_NAME) if _custom_temps.get(PI_AGENT_NAME) is not None else getattr(config.temperatures, PI_AGENT_NAME, 0.5)

    system_prompt = _build_chat_system_prompt(context)

    # Build messages: system + history + new message
    chat_messages_list = [{"role": "system", "content": system_prompt}]
    for msg in state.chat_messages[-21:-1]:
        chat_messages_list.append({
            "role": msg.get("role", "user"),
            "content": _chat_history_content(msg)
        })

    # Build user content with file info
    user_content = message
    if saved_files:
        # Group files by target agent for readable description
        agent_files: Dict[str, List[str]] = {}
        for sf in saved_files:
            agent_files.setdefault(sf["target_agent"], []).append(sf["filename"])
        file_parts = []
        for agent, fnames in agent_files.items():
            label = agent.upper() if agent != PI_AGENT_NAME else "PI"
            file_parts.append(f"{label} Agent: {', '.join(fnames)}")
        user_content += f"\n\n[Attached {len(saved_files)} file(s) — {'; '.join(file_parts)}]"
    if data_file_contents:
        user_content += "\n\n" + "\n\n".join(data_file_contents)

    chat_messages_list.append({"role": "user", "content": user_content})

    # --- Call LLM ---
    llm_client = None
    try:
        llm_client = get_agent_llm_client(state, config, PI_AGENT_NAME, session_id)

        if image_b64_list:
            # Vision API for images
            full_prompt = system_prompt + "\n\nChat History:\n"
            for msg in state.chat_messages[-21:-1]:  # exclude the just-added user msg
                full_prompt += f"\n{msg.get('role', 'user')}: {_chat_history_content(msg)}"
            full_prompt += f"\n\nuser: {user_content}"

            response = await llm_client.chat_with_vision(
                model=pi_model,
                text_prompt=full_prompt,
                images=image_b64_list,
                temperature=pi_temp,
                max_tokens=NO_OUTPUT_TOKEN_CAP,
                prefer_stream=True,
            )
        else:
            from backend.utils.settings_provider import AgentSettingsProvider
            from backend.config import SystemConfig

            provider = AgentSettingsProvider(
                state,
                (
                    config
                    if hasattr(config, "api") and hasattr(config, "context_windows")
                    else SystemConfig()
                ),
                global_client=llm_client,
                session_id=session_id,
            )
            dispatch = await provider.budget_text_dispatch(
                PI_AGENT_NAME,
                chat_messages_list,
                max_tokens=NO_OUTPUT_TOKEN_CAP,
            )
            response = await llm_client.chat(
                model=pi_model,
                messages=dispatch.messages,
                temperature=pi_temp,
                max_tokens=dispatch.max_tokens,
                prefer_stream=True,
            )
            await provider.acknowledge_text_dispatch(PI_AGENT_NAME, dispatch)

        assistant_content = response.content if response.content else "I'm sorry, I couldn't generate a response. Please try again."

    except Exception as e:
        logger.exception("Chat LLM error")
        assistant_content = f"Error communicating with LLM: {str(e)}"
    finally:
        if llm_client is not None:
            try:
                await llm_client.close()
            except Exception:
                logger.warning("Failed to close main chat LLM client", exc_info=True)

    # --- Check for delegation ---
    delegation = _try_parse_delegation(assistant_content)
    if delegation:
        logger.info(f"Chat delegation detected for {session_id}: {delegation.get('plan', '')}")

        await _publish_chat_delegation(
            session_id,
            state,
            delegation,
            user_content,
            image_b64_list,
            saved_files,
            user_message_id,
            followup_id=requested_followup_id,
            branch_id=handoff_branch_id,
            source_context=direction_context,
        )

        return {"status": "processing", "plan": delegation.get("plan", "")}

    # --- Post-process: extract figure references ---
    figure_pattern = re.compile(r'\[\[FIGURE:([\w.-]+)\]\]')
    referenced_names = figure_pattern.findall(assistant_content)
    logger.info(f"Chat post-process: found {len(referenced_names)} FIGURE refs, {len(figure_inventory)} in inventory")

    response_figures, unresolved_references = resolve_figure_references(
        referenced_names, figure_inventory,
    )
    for entry in response_figures:
        # Publication attachments already carry their verified PDF,
        # including PDF-only records and separately named previews.
        if entry.get("figure_role") != "publication" and entry.get("path"):
            pdf_path = Path(entry["path"]).with_suffix(".pdf")
            if pdf_path.exists():
                entry["pdfPath"] = str(pdf_path)
    logger.info(f"Chat post-process: matched {len(response_figures)} existing figures")
    if unresolved_references:
        assistant_content += (
            "\n\nSome referenced figures were unavailable or ambiguous "
            "in the available figure list and were not attached."
        )

    # --- Post-process: extract GENERATE_FIGURE requests ---
    generate_pattern = re.compile(r'\[\[GENERATE_FIGURE:(.*?)\]\]', re.DOTALL)
    generate_requests = generate_pattern.findall(assistant_content)
    logger.info(f"Chat post-process: found {len(generate_requests)} GENERATE_FIGURE requests")

    # Clean markers from text
    cleaned_content = figure_pattern.sub('', assistant_content)
    cleaned_content = generate_pattern.sub('', cleaned_content).strip()
    cleaned_content = re.sub(r'\n{3,}', '\n\n', cleaned_content)

    # Save text response IMMEDIATELY (before figure generation which can take minutes)
    assistant_msg: Dict[str, Any] = {
        "id": _new_chat_message_id(),
        "role": "assistant",
        "content": cleaned_content,
        "timestamp": datetime.now().isoformat(),
        "reply_to": user_message_id,
        "pending_figures": bool(generate_requests),
    }
    if requested_followup_id:
        assistant_msg.update({
            "followup_id": requested_followup_id,
            "branch_id": handoff_branch_id,
        })
    if response_figures:
        assistant_msg["figures"] = list(response_figures)
    state.chat_messages.append(assistant_msg)
    await async_save_session(session_id, state)
    logger.info(f"Chat response: text saved ({len(cleaned_content)} chars, {len(response_figures)} existing figures)")

    # Now try to generate new figures (may take long, but text is already saved)
    if generate_requests:
        try:
            generated = await _generate_figures_in_chat(session_id, state, generate_requests)
            logger.info(f"Chat post-process: generated {len(generated)} figures")
            if generated:
                existing = assistant_msg.get("figures", [])
                assistant_msg["figures"] = existing + generated
        except ChatSourceSelectionError as exc:
            logger.info("Chat figure source was not resolved: %s", exc)
            assistant_msg["content"] += (
                "\n\nFigure generation could not proceed: " + str(exc)
            )
        except Exception as e:
            logger.exception("Chat figure generation failed")
        finally:
            assistant_msg["pending_figures"] = False
            if not await _persist_chat_terminal(session_id, state):
                logger.info(
                    "[%s] Skipping stale final figure completion save",
                    session_id,
                )

    result: Dict[str, Any] = dict(assistant_msg)

    await async_save_session(session_id, state)

    if not await _persist_chat_terminal(session_id, state):
        raise HTTPException(
            status_code=409,
            detail="Chat session generation changed before terminal save",
        )
    return result
