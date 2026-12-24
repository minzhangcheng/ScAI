# Delegation parsing, synthesis prompt, and the agent execution loop.
# Moved verbatim out of backend/routes/chat.py.
"""Chat routes for PI Agent free-form chat with analysis sessions."""
import asyncio
import json
import logging
import re
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, Form, HTTPException, Request, UploadFile, File
from fastapi.responses import JSONResponse

from backend.config import get_session_workspace, get_session_reports, get_session_uploads, get_session_states, PI_AGENT_NAME
from backend.models.schemas import (
    WebSocketMessage,
    AgentType,
    DataFile,
    AnalysisState,
    TaskStatus,
)
from backend.services.session_store import (
    _async_save_session_under_lifecycle,
    ensure_session_loaded,
)
from backend.services.session_lifecycle import (
    assert_generation_writable,
    get_lifecycle_lock,
)
from backend.state import (
    chat_sandboxes,
    sessions,
    workflows,
    state_lock,
)
from backend.utils.config_resolver import resolve_config_for_user
from backend.utils.auth import require_session_ownership
from backend.utils.files import safe_filename, validate_session_id
from backend.utils.formatting import loads_llm_json
from backend.utils.upload import stream_save_file
from backend.services.chat_plans import chat_plan_steps
from backend.utils.settings_provider import AgentSettingsProvider
from backend.services.chat_synthesis_prompt import (
    _build_execution_context,
    _build_synthesis_prompt,
    _build_synthesis_prompt_with_options,
    _execution_scope_note,
    _fit_prompt_to_budget,
    _literature_reference_lines,
    _scaled_evidence_limit,
    _select_execution_records,
    _synthesis_evidence_text,
)
from backend.utils.sandbox import _TPL_NOOP_INSTALL
from backend.utils.websocket_delivery import (
    append_durable_realtime_message,
    send_analysis_json,
)

from .core import _build_chat_context

from .figures import (
    _collect_session_figures,
    _generate_figures_in_chat,
    _release_chat_runtime_deferred,
    _reserve_chat_runtime,
)


import sys
from . import delegation_flow


logger = logging.getLogger(__name__)

CHAT_TEARDOWN_WAIT_SECONDS = 300.0
BIO_DELEGATION_BLOCKED_MESSAGE = (
    "Bioinformatics analysis is available after the main workflow has fully finished."
)
_FINISHED_WORKFLOW_STATUSES = frozenset({
    TaskStatus.COMPLETED,
    TaskStatus.FAILED,
    TaskStatus.STOPPED,
})


def bio_delegation_block_reason(session_id: str, state: AnalysisState) -> Optional[str]:
    """Explain why Chat must not hand work to the bioinformatics agent right now."""
    if session_id not in workflows:
        return None
    if state.status in _FINISHED_WORKFLOW_STATUSES:
        return None
    return BIO_DELEGATION_BLOCKED_MESSAGE


async def wait_for_workflow_teardown(
    session_id: str,
    timeout: Optional[float] = None,
) -> bool:
    """Wait until the finished workflow releases its session registration."""
    if timeout is None:
        timeout = CHAT_TEARDOWN_WAIT_SECONDS
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        if session_id not in workflows:
            return True
        remaining = deadline - loop.time()
        if remaining <= 0:
            return False
        await asyncio.sleep(min(1.0, remaining))


async def _persist_chat_terminal(session_id: str, state: AnalysisState) -> bool:
    """Force-save a terminal chat replacement only for the live generation."""
    try:
        async with get_lifecycle_lock(session_id):
            async with state_lock:
                if sessions.get(session_id) is not state:
                    return False
                assert_generation_writable(session_id, state)
            await _async_save_session_under_lifecycle(
                session_id, state, force=True,
            )
        return True
    except Exception:
        logger.warning(
            "Chat terminal persistence rejected for %s",
            session_id,
            exc_info=True,
        )
        return False


def _replace_latest_delegation_message(
    state: AnalysisState,
    replacement: Dict[str, Any],
) -> bool:
    """Replace the active placeholder without changing its message identity."""
    for index in range(len(state.chat_messages) - 1, -1, -1):
        current = state.chat_messages[index]
        if not current.get("delegation_active"):
            continue
        replacement.setdefault("id", current.get("id") or str(uuid.uuid4()))
        if current.get("reply_to"):
            replacement.setdefault("reply_to", current["reply_to"])
        state.chat_messages[index] = replacement
        return True
    return False


def _active_delegation_identity(state: AnalysisState) -> Dict[str, str]:
    """Return the assistant identity owned by this delegation's latest message."""
    for current in reversed(state.chat_messages):
        if current.get("delegation_active"):
            return {
                key: current[key]
                for key in ("id", "reply_to")
                if current.get(key)
            }
    for current in reversed(state.chat_messages):
        if current.get("role") == "assistant" and current.get("reply_to"):
            return {
                key: current[key]
                for key in ("id", "reply_to")
                if current.get(key)
            }
    return {}


def _replace_latest_chat_terminal(
    state: AnalysisState,
    replacement: Dict[str, Any],
) -> bool:
    """Replace an active placeholder or its already-published terminal message."""
    if _replace_latest_delegation_message(state, replacement):
        return True
    for index in range(len(state.chat_messages) - 1, -1, -1):
        current = state.chat_messages[index]
        if current.get("role") != "assistant" or not current.get("reply_to"):
            continue
        replacement.setdefault("id", current.get("id") or str(uuid.uuid4()))
        replacement.setdefault("reply_to", current["reply_to"])
        state.chat_messages[index] = replacement
        return True
    return False


async def _send_chat_ws(session_id: str, msg_type: str, content: Any):
    """Send a WebSocket message for chat delegation events."""
    delivered = await send_analysis_json(session_id, {
                "type": msg_type,
                "agent": None,
                "content": content,
                "timestamp": datetime.now().isoformat(),
                "id": str(uuid.uuid4()),
    })
    if not delivered:
        logger.warning(f"Chat WS: no connection for {session_id}, message {msg_type} not delivered")

def _try_parse_delegation(content: str) -> Optional[Dict[str, Any]]:
    """Try to parse PI response as a delegation plan. Returns None if not delegation."""
    content = content.strip()
    # Direct JSON
    try:
        parsed = loads_llm_json(content)
        if isinstance(parsed, dict) and parsed.get("delegation") is True:
            delegates = parsed.get("delegates", [])
            if isinstance(delegates, list) and len(delegates) > 0:
                parsed["plan"] = chat_plan_steps(parsed.get("plan"))
                return parsed
    except (json.JSONDecodeError, ValueError):
        pass
    # JSON inside markdown code block
    match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', content, re.DOTALL)
    if match:
        try:
            parsed = loads_llm_json(match.group(1))
            if isinstance(parsed, dict) and parsed.get("delegation") is True:
                delegates = parsed.get("delegates", [])
                if isinstance(delegates, list) and len(delegates) > 0:
                    parsed["plan"] = chat_plan_steps(parsed.get("plan"))
                    return parsed
        except (json.JSONDecodeError, ValueError):
            pass
    return None

async def _execute_chat_agent(
    session_id: str,
    state: Any,
    agent_name: str,
    instruction: str,
    llm_client: Any,
    message_callback,
    saved_files: List[Dict[str, Any]],
    *,
    plan: Any = None,
    request: str = "",
) -> Tuple[Dict[str, Any], List[Any]]:
    """Reserve the shared runtime; the inner path enforces is_forward_resume_blocked."""
    reservation = None
    if agent_name == "bioinformatics":
        reservation = await _reserve_chat_runtime(
            session_id,
            allow_existing_chat_owner=True,
        )
        if reservation is None:
            raise HTTPException(
                status_code=409,
                detail="Another owner already holds this session runtime",
            )
    try:
        return await _execute_chat_agent_inner(
            session_id,
            state,
            agent_name,
            instruction,
            llm_client,
            message_callback,
            saved_files,
            plan=plan,
            request=request,
        )
    finally:
        if reservation is not None:
            await _release_chat_runtime_deferred(session_id, reservation)


async def _execute_chat_agent_inner(
    session_id: str,
    state: Any,
    agent_name: str,
    instruction: str,
    llm_client: Any,
    message_callback,
    saved_files: List[Dict[str, Any]],
    *,
    plan: Any = None,
    request: str = "",
) -> Tuple[Dict[str, Any], List[Any]]:
    """Execute a single agent in chat delegation context."""
    from backend.utils.sandbox import LocalJupyterSandbox
    from backend.utils.agent_llm import get_agent_llm_client

    user_id = getattr(state, "user_id", "") if state else ""
    extra_clients: List[Any] = []
    config = await resolve_config_for_user(user_id)

    # Provider for hot-reloadable settings; global_client is the per-agent
    # client already resolved by the caller via get_agent_llm_client.
    provider = AgentSettingsProvider(
        state, config, global_client=llm_client, session_id=session_id
    )

    async def _send_agent_msg(msg_type: str, content: Any, agent_type: AgentType):
        msg = WebSocketMessage(type=msg_type, agent=agent_type, content=content)
        await message_callback(msg)

    agent_type = AgentType(agent_name)
    await _send_agent_msg("status", f"Starting {agent_name} analysis...", agent_type)

    if agent_name == "bioinformatics":
        from backend.agents.bioinformatics_agent import BioinformaticsAgent
        from backend.utils.runtime_apply import (
            is_forward_resume_blocked,
            state_runtime_coherence,
        )

        coherence = state_runtime_coherence(state)
        if is_forward_resume_blocked(
            getattr(state, "runtime_restore_status", "complete"),
            coherence=coherence,
        ):
            # The workflow refuses to run forward on a kernel that does not match
            # the state (lifecycle resume and workflow.run/resume all check this).
            # Chat delegation used to bypass that entirely: it would start a fresh
            # sandbox with nothing in it while the delegation prompt asserts every
            # earlier result is still loaded, so the agent burns steps discovering
            # that `adata` is undefined.
            if coherence == "stale":
                warning = (
                    "The last saved runtime is behind this analysis because the "
                    "most recent save failed, so bioinformatics analysis cannot "
                    "continue from chat. Use Recover to return to the last saved "
                    "runtime, then try again."
                )
            else:
                warning = (
                    "This session's kernel runtime is unavailable (it was restored or "
                    "imported without in-memory state), so bioinformatics analysis "
                    "cannot run from chat -- there are no variables from the earlier "
                    "run to build on. Use Re-run to recompute the analysis from the "
                    "session's data files first."
                )
            await _send_agent_msg("error", warning, agent_type)
            return (
                {
                    "summary": warning,
                    "findings": [],
                    "figures": [],
                    "error": "runtime_unavailable",
                },
                extra_clients,
            )

        # Create sandbox with session restore
        sandbox = LocalJupyterSandbox(
            session_id=session_id,
            state_dir=str(get_session_states(session_id)),
            working_dir=str(get_session_workspace(session_id)),
            timeout=config.sandbox_timeout if hasattr(config, 'sandbox_timeout') else 120
        )

        # Create literature agent for callbacks
        lit_config = state.literature_config or {}

        from backend.agents.literature_agent import LiteratureAgent
        literature_agent = LiteratureAgent(
            settings_provider=provider,
            literature_mode=lit_config.get("mode", "pubmed_llm"),
            deep_research_model=lit_config.get("deep_research_model", "o4-mini-deep-research"),
            deep_research_llm_base_url=lit_config.get("deep_research_llm_base_url", ""),
            deep_research_api_key=lit_config.get("deep_research_api_key", ""),
            google_api_key=lit_config.get("google_api_key", ""),
            pubmed_email=lit_config.get("pubmed_email", ""),
            max_search_rounds=lit_config.get("max_search_rounds", 20),
            proxy_url=config.api.proxy_url if config.api else None,
        )
        from backend.agents.pi_agent import PIAgent
        from .reviews import ChatReviewCallbacks, run_reviewed_analysis
        # Reviewers must resolve their own endpoints, not inherit the executor's
        # per-agent endpoint as though it were the installation default.
        review_client = get_agent_llm_client(state, config, "workflow", session_id)
        review_provider = AgentSettingsProvider(
            state, config, global_client=review_client, session_id=session_id,
        )
        literature_pi_agent = PIAgent(settings_provider=review_provider)
        literature_pi_agent.set_session(session_id)

        async def lit_callback(topic: str) -> str:
            result = await literature_agent.process(
                state,
                topic,
                use_deep_research=True,
                pi_plan_fn=literature_pi_agent.plan_literature_search,
                pi_review_fn=literature_pi_agent.review_literature_search,
                research_context=f"Project question: {state.initial_instruction}",
            )
            report = str(result.get("report") or "")
            note = str(result.get("note") or result.get("source_provenance") or "")
            return f"{report}\n\nSource note: {note}".strip() if note else report

        async def pi_callback(question: str, context: str) -> str:
            await _send_agent_msg("pi_question", f"Question: {question}\nContext: {context}", AgentType.BIOINFORMATICS)
            prompt = (
                f"The bioinformatics analyst is asking for your guidance:\n\n"
                f"CURRENT CHAT TASK AND USER SCOPE:\n{instruction}\n\n"
                f"QUESTION: {question}\n\nCONTEXT: {context}\n\n"
                "Provide clear, actionable guidance within this Chat task. "
                "The original user's requested scope takes precedence over "
                "intermediate suggestions and broader project goals. If a "
                "scientific concern requires expanding the task, explain the "
                "concern and suggest a separate follow-up instead of directing "
                "additional work in this execution."
            )
            answer = await literature_pi_agent.chat_without_history(prompt)
            await _send_agent_msg("pi_response", answer, AgentType.PI)
            return answer

        async def annotate_callback(cluster_markers, tissue, organism,
                                    analysis_log=None, database_priors=None,
                                    annotation_source=None):
            if not cluster_markers:
                return {
                    "status": "error",
                    "annotations": {},
                    "error": "cluster_markers is empty. Run rank_genes_groups and extract markers first."
                }
            await _send_agent_msg("status", f"Annotating {len(cluster_markers)} clusters via literature...", AgentType.LITERATURE)
            # The executor owns source validation and applies the returned labels
            # to annotation_source; the literature lookup needs biological context.
            return await literature_agent.annotate_clusters(
                cluster_markers=cluster_markers,
                tissue=tissue,
                organism=organism,
                state=state,
            )

        async def agent_msg_callback(msg_type: str, content: str):
            await _send_agent_msg(msg_type, content, AgentType.BIOINFORMATICS)

        reviews = ChatReviewCallbacks(
            state, review_provider, literature_pi_agent, _send_agent_msg,
            pi_callback, sandbox, instruction=instruction,
        )
        bio_agent = BioinformaticsAgent(
            settings_provider=provider,
            sandbox=sandbox,
            literature_callback=lit_callback,
            pi_callback=pi_callback,
            annotate_clusters_callback=annotate_callback,
            message_callback=agent_msg_callback,
            supervisor_callback=reviews.supervise,
            figure_review_callback=reviews._figure_review_callback,
        )
        bio_agent.set_session(session_id)
        reviews.bioinformatics_agent = bio_agent

        chat_sandboxes[session_id] = sandbox
        started = False
        try:
            await sandbox.start()
            started = True
            from .source_selection import select_chat_source

            source_decision = await select_chat_source(
                literature_pi_agent, sandbox, state, instruction,
            )
            async def persist_review():
                if not await _persist_chat_terminal(session_id, state):
                    raise RuntimeError("Chat review state could not be persisted for its owner")

            result = await run_reviewed_analysis(
                state=state, instruction=instruction, bio_agent=bio_agent,
                reviews=reviews, persist=persist_review,
                collect_figures=lambda scopes: _collect_session_figures(
                    session_id, state=state, run_scope_ids=scopes,
                ),
                execution_context=_build_execution_context,
                source_decision=source_decision,
                plan=plan,
                request=request,
            )
            # These records live on AnalysisState. Include them in the PI
            # handoff so Methods are grounded in registered panels and
            # parameters instead of only in prose findings.
            result["score_definitions"] = [
                score.model_dump(mode="json")
                if hasattr(score, "model_dump") else score
                for score in (getattr(state, "score_definitions", None) or [])
            ]
            return result, extra_clients
        finally:
            try:
                from backend.services.session_lifecycle import (
                    is_session_tombstoned,
                )

                await sandbox.stop(
                    save=started and not is_session_tombstoned(session_id)
                )
            except Exception:
                logger.warning("Failed to stop delegation sandbox during cleanup", exc_info=True)
            finally:
                if getattr(sandbox, "km", None) is None:
                    if chat_sandboxes.get(session_id) is sandbox:
                        chat_sandboxes.pop(session_id, None)
                try:
                    await review_provider.cleanup()
                finally:
                    await review_client.close()

    elif agent_name == "pathology":
        from backend.agents.pathology_agent import PathologyAgent

        pathology_agent = PathologyAgent(
            settings_provider=provider,
            tile_size=config.image_tile_size if hasattr(config, 'image_tile_size') else 1024,
            max_tiles=50,
        )
        result = await pathology_agent.process(state, instruction)
        return result, extra_clients

    elif agent_name == "biochemistry":
        from backend.agents.biochemistry_agent import BiochemistryAgent

        biochem_agent = BiochemistryAgent(
            settings_provider=provider,
        )
        result = await biochem_agent.process(state, instruction)
        return result, extra_clients

    elif agent_name == "literature":
        from backend.agents.literature_agent import LiteratureAgent
        lit_config = state.literature_config or {}

        lit_agent = LiteratureAgent(
            settings_provider=provider,
            literature_mode=lit_config.get("mode", "pubmed_llm"),
            deep_research_model=lit_config.get("deep_research_model", "o4-mini-deep-research"),
            deep_research_llm_base_url=lit_config.get("deep_research_llm_base_url", ""),
            deep_research_api_key=lit_config.get("deep_research_api_key", ""),
            google_api_key=lit_config.get("google_api_key", ""),
            pubmed_email=lit_config.get("pubmed_email", ""),
            max_search_rounds=lit_config.get("max_search_rounds", 20),
            proxy_url=config.api.proxy_url if config.api else None,
        )
        result = await lit_agent.process(state, instruction)
        return result, extra_clients

    else:
        raise ValueError(f"Unknown agent for chat delegation: {agent_name}")

async def _run_chat_delegation(
    session_id: str,
    state: Any,
    delegation: Dict[str, Any],
    user_message: str,
    image_b64_list: List[str],
    saved_files: List[Dict[str, Any]],
):
    delegation_flow.bind_facade(sys.modules[__name__])
    return await delegation_flow._run_chat_delegation(
        session_id,
        state,
        delegation,
        user_message,
        image_b64_list,
        saved_files,
    )
