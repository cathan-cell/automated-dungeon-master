"""Human-in-the-loop (HITL) confirmation hooks for high-stakes tool executions.

Guards irreversible or high-impact Campaign Bible mutations (such as killing or
imprisoning an NPC, ticking a faction clock by >= 2 segments, closing/failing a
quest, or mutating top-level campaign metadata) via both:
- An ADK ``before_tool_callback`` hook that intercepts high-stakes tool calls
  and requests explicit human confirmation before allowing execution.
- Native ADK ``FunctionTool(..., require_confirmation=...)`` wrappers for
  callers using ADK's built-in pause/resume HITL confirmation protocol.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any

from google.adk.tools import base_tool, function_tool
from google.adk.tools import tool_context as tool_context_lib

from automated_dungeon_master import observability

_HIGH_STAKES_NPC_STATUSES = frozenset({"dead", "imprisoned", "missing"})
_HIGH_STAKES_QUEST_STATUSES = frozenset({"completed", "failed", "abandoned"})


@dataclasses.dataclass(frozen=True)
class ConfirmationRequest:
    """Structured human confirmation prompt emitted before a high-stakes tool call."""

    tool_name: str
    reason: str
    args: Mapping[str, Any]


ConfirmationHandler = Callable[[ConfirmationRequest], bool]


def assess_high_stakes_reason(
    tool_name: str,
    args: Mapping[str, Any],
    *,
    clock_delta_threshold: int = 2,
) -> str | None:
    """Returns a human-readable risk reason if ``tool_name(args)`` is high-stakes.

    Args:
        tool_name: Name of the ADK tool being invoked.
        args: Keyword arguments proposed by the LLM.
        clock_delta_threshold: Minimum absolute faction clock change considered
            high-stakes (defaults to 2 segments).

    Returns:
        Descriptive confirmation reason string if approval is required, or None
        when the tool call is low-risk and may proceed automatically.
    """
    if tool_name == "upsert_npc":
        status = str(args.get("status", "")).strip().lower()
        if status in _HIGH_STAKES_NPC_STATUSES:
            npc_name = str(args.get("name", "unknown NPC"))
            return (
                f"Changing NPC {npc_name!r} status to {status!r} is a major "
                "canonical continuity event."
            )
    elif tool_name == "advance_faction_clock":
        raw_delta = args.get("delta", 0)
        try:
            delta = int(raw_delta)
        except (TypeError, ValueError):
            delta = 0
        if abs(delta) >= clock_delta_threshold:
            faction_id = str(args.get("faction_id", "unknown faction"))
            return (
                f"Shifting faction {faction_id!r} clock by {delta:+d} segments "
                "may trigger a major world event."
            )
    elif tool_name == "upsert_quest":
        status = str(args.get("status", "")).strip().lower()
        if status in _HIGH_STAKES_QUEST_STATUSES:
            title = str(args.get("title", "unknown quest"))
            return (
                f"Marking quest {title!r} as {status!r} closes an adventure thread."
            )
    elif tool_name == "update_campaign_overview":
        return "Updating top-level campaign overview metadata."
    return None


def make_cli_confirmation_handler(
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> ConfirmationHandler:
    """Creates an interactive terminal ``[y/N]`` confirmation handler."""

    def _confirm(request: ConfirmationRequest) -> bool:
        safe_args = observability.redact_pii_value(dict(request.args))
        output_fn(
            f"\n[HITL CONFIRMATION REQUIRED] Tool `{request.tool_name}`\n"
            f"  Reason: {request.reason}\n"
            f"  Args:   {safe_args}"
        )
        try:
            answer = input_fn("Approve tool execution? [y/N]: ").strip().lower()
        except EOFError:
            return False
        return answer in ("y", "yes")

    return _confirm


def make_hitl_before_tool_callback(
    *,
    confirmation_handler: ConfirmationHandler | None = None,
    require_confirmation: bool = False,
    clock_delta_threshold: int = 2,
) -> Callable[
    [base_tool.BaseTool, dict[str, Any], tool_context_lib.ToolContext],
    dict[str, Any] | None,
]:
    """Builds an ADK ``before_tool_callback`` enforcing HITL approval on risky tools.

    When ``require_confirmation`` is True (or ``confirmation_handler`` is
    explicitly supplied), high-stakes tool calls are intercepted before
    execution:
    - If approved by ``confirmation_handler``, returns ``None`` so ADK executes
      the tool normally.
    - If denied (or no handler is available while ``require_confirmation`` is
      True), short-circuits execution and returns a structured recoverable
      error envelope telling the LLM that human approval was declined.

    Args:
        confirmation_handler: Callback receiving a ``ConfirmationRequest`` and
            returning True to approve or False to reject.
        require_confirmation: Whether high-stakes tool interception is active.
        clock_delta_threshold: Minimum faction clock jump triggering review.

    Returns:
        Callable matching ADK's ``BeforeToolCallback`` signature.
    """
    active = require_confirmation or confirmation_handler is not None
    slog = observability.get_structured_logger(__name__)

    def _before_tool(
        tool: base_tool.BaseTool,
        args: dict[str, Any],
        tool_context: tool_context_lib.ToolContext,
    ) -> dict[str, Any] | None:
        del tool_context
        if not active:
            return None
        reason = assess_high_stakes_reason(
            tool.name, args, clock_delta_threshold=clock_delta_threshold
        )
        if reason is None:
            return None

        request = ConfirmationRequest(
            tool_name=tool.name,
            reason=reason,
            args=dict(args),
        )
        approved = (
            bool(confirmation_handler(request))
            if confirmation_handler is not None
            else False
        )
        slog.info(
            "hitl_tool_decision",
            tool_name=tool.name,
            approved=approved,
            reason=reason,
        )
        if approved:
            return None
        return {
            "ok": False,
            "confirmation_required": True,
            "error": (
                f"Human confirmation denied for high-stakes tool "
                f"`{tool.name}`: {reason}"
            ),
            "hint": (
                "Explain the proposed canonical change to the human DM and ask "
                "for explicit approval or an alternative action."
            ),
        }

    return _before_tool


def wrap_tool_with_adk_confirmation(
    func: Callable[..., Any],
    *,
    clock_delta_threshold: int = 2,
) -> function_tool.FunctionTool:
    """Wraps a tool callable in ADK's native ``FunctionTool(require_confirmation=...)``.

    Useful for ADK web/server deployments that use ADK's built-in pause/resume
    confirmation protocol rather than synchronous terminal prompts.
    """
    tool_name = getattr(func, "__name__", "tool")

    def _needs_confirmation(**kwargs: Any) -> bool:
        return (
            assess_high_stakes_reason(
                tool_name,
                kwargs,
                clock_delta_threshold=clock_delta_threshold,
            )
            is not None
        )

    return function_tool.FunctionTool(
        func, require_confirmation=_needs_confirmation
    )
