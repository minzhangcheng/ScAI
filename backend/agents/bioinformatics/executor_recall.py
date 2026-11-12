"""Read-only recall handler for retained session history."""
from __future__ import annotations

import logging

from ...services.working_memory import recall_text
from .executor_dispatch import ToolAction

logger = logging.getLogger(__name__)


def bind_facade(facade) -> None:
    globals().update(
        {name: value for name, value in vars(facade).items() if not name.startswith("__")}
    )


async def handle_recall_prior_work(context, tool_call) -> ToolAction:
    args = tool_call.arguments or {}
    content = recall_text(
        context.state,
        kind=str(args.get("kind") or ""),
        identifier=str(args.get("id") or ""),
        query=str(args.get("query") or ""),
        current_receipts=getattr(context.agent, "code_history", None) or (),
    )
    context.messages.append({
        "role": "tool",
        "tool_call_id": tool_call.id,
        "content": content,
    })
    return ToolAction.CONTINUE
