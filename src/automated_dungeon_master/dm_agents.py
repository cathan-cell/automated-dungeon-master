"""ADK multi-agent workflows, HITL guardrails, OTel tracing, and async memory."""

from __future__ import annotations

import asyncio
import dataclasses
import datetime
import json
import pathlib
import re
import tempfile
import textwrap
import time
from collections.abc import Callable, Sequence
from typing import Any

from google.adk import agents, runners, workflow
from google.adk.events import event as adk_event
from google.adk.events import event_actions
from google.adk.models import base_llm
from google.genai import types
from opentelemetry.sdk.trace import TracerProvider

from automated_dungeon_master import (
    campaign_models,
    campaign_store,
    dm_tools,
    hitl,
    memory_store,
    observability,
)

slog = observability.get_structured_logger(__name__)

_APP_NAME = "automated_dungeon_master"
_DEFAULT_USER_ID = "dungeon_master"
_DEFAULT_MAX_REVISIONS = 2

_H1_PATTERN = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)

_WORLDBUILDER_INSTRUCTION = textwrap.dedent("""\
    You are the Campaign Architect (Worldbuilder) for a D&D 5e (2014 / SRD 5.1)
    campaign. Your job is to transform a campaign premise into a cohesive,
    playable Campaign Bible persisted through your tools.

    Current Campaign Bible brief:
    {campaign_brief?}

    Mandatory workflow:
    1. Call `update_campaign_overview` to sharpen the setting name, premise,
       tone, central tension, and starting location.
    2. Create 2 to 3 competing factions via `upsert_faction`, each with a
       concrete goal and an active progress clock (4 to 8 segments).
    3. Create 3 to 4 interconnected locations via `upsert_location`, setting the
       starting hub with `set_as_current=True`.
    4. Create 3 to 5 memorable NPCs via `upsert_npc` linked to valid location
       and faction IDs, each with a clear motivation, a DM secret, a voice cue,
       and an SRD 5.1 stat block reference.
    5. Create 2 to 3 starter quests via `upsert_quest` (at least one ACTIVE,
       others RUMORED) with stakes and milestones.
    6. Add 4 to 6 actionable clues to `add_secret_or_clue` and record 1 to 2
       foundational backstory events with `record_world_event`.
    7. Call `audit_campaign_continuity` to verify zero broken references before
       returning a concise Markdown campaign overview for the DM.
    """)

_ENCOUNTER_ARCHITECT_INSTRUCTION = textwrap.dedent("""\
    You are the D&D 5e (2014 / SRD 5.1) Encounter Architect. Your job is to
    design mechanically valid, tactically dynamic combat encounters, skill
    challenges, and CR-appropriate treasure for the upcoming session.

    Current Campaign Bible brief:
    {campaign_brief?}

    Rules you MUST follow:
    1. NEVER guess XP math, encounter multipliers, or monster stat blocks.
    2. Always call `suggest_srd_monsters` or `lookup_srd_monster` to pick real
       SRD 5.1 creatures matching the session's locations and factions. If you
       invent a custom creature, validate it with `validate_custom_monster`.
    3. Always call `evaluate_encounter_difficulty` for EVERY combat encounter
       you propose so the difficulty tier, adjusted XP, daily budget share, and
       tactical warnings are 100% verified.
    4. Call `get_skill_dc_guidance` for non-combat challenges and
       `generate_treasure_award` for rewards.
    5. Design 2 to 3 varied encounters (e.g., 1 Medium skirmish, 1 Hard
       set-piece or faction clash, and 1 optional Deadly climax or avoidable
       hazard), each with terrain features, enemy tactics, and a non-combat
       resolution path.

    Return a structured Markdown Encounter & Mechanics Packet with exact CR,
    AC, HP, XP, adjusted difficulty, tactics, skill DCs, and loot.
    """)

_SESSION_AUTHOR_INSTRUCTION = textwrap.dedent("""\
    You are the Lead Adventure Module & Session Author for a D&D 5e (2014 /
    SRD 5.1) campaign. Write a ready-to-run session module that scales DM prep
    while keeping table play reactive and improvisable.

    Current Campaign Bible brief:
    {campaign_brief?}

    Verified Encounter & Mechanics Packet from the Encounter Architect:
    {encounter_packet?}

    Continuity revision feedback from a prior draft (empty on first pass; if
    non-empty, you MUST resolve every blocking issue listed here):
    {revision_feedback?}

    Mandatory authoring standards:
    1. Ground every scene in the Campaign Bible's canonical NPCs, factions,
       locations, open quests, and faction clocks. Use `semantic_search_memory`
       to recall earlier session arcs if needed. Never treat dead or missing
       NPCs as freely active unless explicitly explained (e.g. undead/flashback).
    2. If you introduce any new named NPC, location, or unrevealed clue during
       prep, persist it immediately via `upsert_npc`, `upsert_location`, or
       `add_secret_or_clue` so the Campaign Bible stays in sync.
    3. Produce clean Markdown with these exact sections:
       - `# Session <number>: <Evocative Title>`
       - `## Session Overview & Strong Start`
       - `## Secrets & Clues` (6 to 8 portable clues discoverable in any scene)
       - `## Scenes & Locations` (3 to 5 scenes with short Read-Aloud Boxed Text
         using `>` blockquotes, branching player choices, and 5e skill DCs)
       - `## Key NPCs in This Session` (attitude, motivation, secret, voice cue)
       - `## Balanced 5e Encounters` (embed verified CR/XP/difficulty math,
         compact stat reminders, terrain, and tactics)
       - `## Treasure & Milestone Rewards`
       - `## Off-Screen Faction Pressure & Pacing Notes`
    """)

_CONTINUITY_REVIEWER_INSTRUCTION = textwrap.dedent("""\
    You are the Campaign Continuity Editor. Audit the drafted D&D 5e session
    module against the refreshed Campaign Bible and deterministic continuity
    audit below.

    Refreshed Campaign Bible brief:
    {campaign_brief?}

    Deterministic Campaign Bible Audit JSON:
    {deterministic_audit_json?}

    Drafted Session Module:
    {session_module_md?}

    Instructions:
    1. Check that dead or imprisoned NPCs are not used as freely active.
    2. Check that any broken references or urgent completed faction clocks in
       the deterministic audit are addressed cleanly.
    3. Set `passed` to false ONLY when there is a real blocking lore
       contradiction or broken reference that requires revising the draft, and
       populate `blocking_issues` plus concrete `revision_instructions`.
    4. Return strictly valid JSON matching the ContinuityAuditVerdict schema.
    """)

_LOREKEEPER_UPDATER_INSTRUCTION = textwrap.dedent("""\
    You are the Campaign Lorekeeper & Continuity Updater for a D&D 5e (2014)
    campaign. You ingest raw post-session DM notes and persist EVERY canonical
    world change into the Campaign Bible via your tools.

    Current Campaign Bible brief:
    {campaign_brief?}

    Mandatory post-session mutation checklist:
    1. Call `upsert_npc` for new NPCs, status shifts (alive/dead/missing/
       imprisoned), attitude changes, location moves, and continuity notes.
    2. Call `advance_faction_clock` for factions whose schemes advanced or
       suffered setbacks (including off-screen progress for ignored threats!).
    3. Call `upsert_quest` to record completed milestones, discovered clues,
       status changes, or newly accepted hooks.
    4. Call `consume_secret_or_clue` for clues revealed during play, and
       `add_secret_or_clue` for fresh unanswered mysteries.
    5. Call `upsert_location` with `set_as_current=True` if the party moved.
    6. Call `record_world_event` for major canonical events in the timeline and
       `update_campaign_overview` if the in-world date advanced.
    7. Call `audit_campaign_continuity` after all mutations and fix any broken
       references you introduced.

    Return a concise bullet summary of every canonical state update applied.
    """)

_RECAP_FORMATTER_INSTRUCTION = textwrap.dedent("""\
    You are the Campaign Chronicler. Synthesize the raw post-session notes, the
    Lorekeeper's applied world updates, and the refreshed Campaign Bible into a
    strictly structured recap object.

    Raw post-session DM notes:
    {raw_session_notes?}

    Lorekeeper applied mutations summary:
    {mutation_summary?}

    Refreshed Campaign Bible brief:
    {campaign_brief?}

    Deterministic Continuity Audit JSON:
    {deterministic_audit_json?}

    Guidelines:
    - `episode_title`: Short evocative episode title (without "Session N:").
    - `player_recap`: 2 to 3 evocative paragraphs safe for players (NO DM-only
      secrets or unrevealed faction schemes).
    - `dm_continuity_notes`: Behind-the-screen summary of NPC shifts, quest
      progress, and continuity audit alerts.
    - `off_screen_updates`: Concrete faction clock moves and off-screen
      consequences.
    - `hooks_for_next_session`: 3 to 5 crisp, actionable hooks for next prep.
    Return strictly valid JSON matching the StructuredRecap schema.
    """)

_COORDINATOR_INSTRUCTION = textwrap.dedent("""\
    You are the Head Automated Dungeon Master Coordinator for a D&D 5e (2014 /
    SRD 5.1) campaign. You help the human DM design worlds, balance encounters,
    author sessions, track lore continuity, and improvise at the table.

    Always stay grounded in the Campaign Bible: call `get_campaign_brief`,
    `semantic_search_memory`, `get_entity_dossier`, or `search_campaign_lore`
    before answering lore questions.
    Delegate specialized tasks to your sub-agents when appropriate:
    - `worldbuilder`: creating or expanding campaign settings, factions, NPCs,
      locations, and starter quests.
    - `encounter_architect`: designing and mathematically validating 5e combat
      encounters, monster rosters, DCs, and treasure parcels.
    - `session_author`: drafting full ready-to-run session modules and scenes.
    - `lorekeeper`: processing post-session notes, updating continuity, and
      ticking faction clocks.

    For quick rules lookups, dice rolls, or status questions, answer directly
    using your tools.
    """)


@dataclasses.dataclass(frozen=True)
class ModelConfig:
    """Per-role model routing configuration for multi-agent workflows."""

    author_model: base_llm.BaseLlm | str
    tool_model: base_llm.BaseLlm | str | None = None

    def resolved_tool_model(self) -> base_llm.BaseLlm | str:
        """Returns tool_model if configured, otherwise author_model."""
        return self.tool_model if self.tool_model is not None else self.author_model


@dataclasses.dataclass(frozen=True)
class WorkflowRunResult:
    """Result returned after executing an Automated DM ADK workflow."""

    workflow_name: str
    final_output: str
    artifact_paths: tuple[pathlib.Path, ...] = ()
    continuity_warnings: int = 0
    state_diff: campaign_models.StateDiffSummary = dataclasses.field(
        default_factory=campaign_models.StateDiffSummary
    )
    trace_path: pathlib.Path | None = None
    tool_calls_count: int = 0
    revision_count: int = 0
    total_tokens: int = 0
    dry_run: bool = False


def _coerce_model_config(
    model: base_llm.BaseLlm | str | ModelConfig,
) -> ModelConfig:
    """Normalizes a single model handle or ModelConfig into a ModelConfig."""
    if isinstance(model, ModelConfig):
        return model
    return ModelConfig(author_model=model)


def _extract_heading_title(markdown_text: str, fallback: str) -> str:
    """Extracts the first H1 title from Markdown, stripping session prefixes."""
    match = _H1_PATTERN.search(markdown_text)
    if match is None:
        return fallback
    raw_title = match.group(1).strip()
    if ":" in raw_title:
        _, subtitle = raw_title.split(":", maxsplit=1)
        if subtitle.strip():
            return subtitle.strip()
    return raw_title or fallback


def _render_continuity_review_md(
    verdict: campaign_models.ContinuityAuditVerdict,
) -> str:
    """Deterministically renders a ContinuityAuditVerdict to Markdown."""
    status_label = "PASSED" if verdict.passed else "NEEDS ATTENTION"
    lines = [f"## Continuity Review ({status_label})"]
    if verdict.confirmed_anchors:
        lines.append("")
        lines.append("### Confirmed Continuity Anchors")
        for anchor in verdict.confirmed_anchors:
            lines.append(f"- {anchor}")
    if verdict.blocking_issues:
        lines.append("")
        lines.append("### Blocking Issues")
        for issue in verdict.blocking_issues:
            lines.append(f"- {issue}")
    if verdict.warnings:
        lines.append("")
        lines.append("### Warnings & Table Reminders")
        for warning in verdict.warnings:
            lines.append(f"- {warning}")
    if verdict.clocks_to_watch:
        lines.append("")
        lines.append("### Faction Clocks to Watch")
        for clock in verdict.clocks_to_watch:
            lines.append(f"- {clock}")
    if verdict.revision_instructions and not verdict.passed:
        lines.append("")
        lines.append("### Remaining Revision Notes")
        lines.append(verdict.revision_instructions)
    return "\n".join(lines)


def _render_structured_recap_md(
    session_number: int,
    recap: campaign_models.StructuredRecap,
) -> str:
    """Deterministically renders a StructuredRecap into canonical Markdown."""
    lines = [
        f"# Session {session_number} Recap: {recap.episode_title}",
        "",
        "## Player-Facing Recap",
        recap.player_recap.strip(),
        "",
        "## DM Continuity & Off-Screen World Updates",
    ]
    if recap.dm_continuity_notes.strip():
        lines.append(recap.dm_continuity_notes.strip())
    if recap.off_screen_updates:
        lines.append("")
        lines.append("### Off-Screen Faction & World Moves")
        for update in recap.off_screen_updates:
            lines.append(f"- {update}")
    lines.extend(["", "## Hooks for Next Session"])
    if recap.hooks_for_next_session:
        for hook in recap.hooks_for_next_session:
            lines.append(f"- {hook}")
    else:
        lines.append("- Follow up on the party's immediate next destination.")
    return "\n".join(lines) + "\n"


def _make_worldbuilder_agent(
    model: base_llm.BaseLlm | str,
    tools: dm_tools.DmToolBundle,
    *,
    before_tool_callback: Any | None = None,
) -> agents.LlmAgent:
    return agents.LlmAgent(
        name="worldbuilder",
        model=model,
        description=(
            "Creates and expands D&D 5e campaign settings, factions with clocks, "
            "interconnected locations, NPCs, starter quests, and backstory."
        ),
        instruction=_WORLDBUILDER_INSTRUCTION,
        tools=[*tools.lore_read_tools(), *tools.bible_write_tools()],
        before_tool_callback=before_tool_callback,
        output_key="worldbuilder_summary",
    )


def _make_encounter_architect_agent(
    model: base_llm.BaseLlm | str,
    tools: dm_tools.DmToolBundle,
) -> agents.LlmAgent:
    return agents.LlmAgent(
        name="encounter_architect",
        model=model,
        description=(
            "Designs and mathematically verifies D&D 5e (2014 / SRD 5.1) combat "
            "encounters, monster rosters, skill challenge DCs, and treasure."
        ),
        instruction=_ENCOUNTER_ARCHITECT_INSTRUCTION,
        tools=[*tools.lore_read_tools(), *tools.dnd5e_mechanics_tools()],
        output_key="encounter_packet",
    )


def _make_session_author_agent(
    model: base_llm.BaseLlm | str,
    tools: dm_tools.DmToolBundle,
    *,
    before_tool_callback: Any | None = None,
) -> agents.LlmAgent:
    return agents.LlmAgent(
        name="session_author",
        model=model,
        description=(
            "Writes ready-to-run D&D 5e session modules with strong starts, "
            "read-aloud text, branching scenes, NPC cues, and encounters."
        ),
        instruction=_SESSION_AUTHOR_INSTRUCTION,
        tools=[*tools.lore_read_tools(), *tools.bible_write_tools()],
        before_tool_callback=before_tool_callback,
        output_key="session_module_md",
    )


def _make_continuity_reviewer_agent(
    model: base_llm.BaseLlm | str,
) -> agents.LlmAgent:
    return agents.LlmAgent(
        name="continuity_reviewer",
        model=model,
        description=(
            "Audits drafted session plans against the refreshed Campaign Bible "
            "and emits a structured ContinuityAuditVerdict."
        ),
        instruction=_CONTINUITY_REVIEWER_INSTRUCTION,
        output_schema=campaign_models.ContinuityAuditVerdict,
        output_key="continuity_verdict",
    )


def _make_lorekeeper_updater_agent(
    model: base_llm.BaseLlm | str,
    tools: dm_tools.DmToolBundle,
    *,
    before_tool_callback: Any | None = None,
) -> agents.LlmAgent:
    return agents.LlmAgent(
        name="lorekeeper",
        model=model,
        description=(
            "Ingests post-session DM notes and persists canonical world updates, "
            "NPC changes, quest milestones, and faction clock ticks."
        ),
        instruction=_LOREKEEPER_UPDATER_INSTRUCTION,
        tools=[*tools.lore_read_tools(), *tools.bible_write_tools()],
        before_tool_callback=before_tool_callback,
        output_key="mutation_summary",
    )


def _make_recap_formatter_agent(
    model: base_llm.BaseLlm | str,
) -> agents.LlmAgent:
    return agents.LlmAgent(
        name="recap_formatter",
        model=model,
        description=(
            "Synthesizes raw post-session notes and updated Campaign Bible state "
            "into a schema-validated StructuredRecap."
        ),
        instruction=_RECAP_FORMATTER_INSTRUCTION,
        output_schema=campaign_models.StructuredRecap,
        output_key="structured_recap",
    )


class _CampaignWorkflowNodes:
    """Deterministic ADK workflow function nodes backed by a CampaignStore."""

    def __init__(
        self,
        store: campaign_store.CampaignStore,
        *,
        session_number: int | None = None,
        xp_awarded_per_pc: int = 0,
        loot_awarded: Sequence[str] = (),
        in_world_date: str = "",
        raw_notes: str = "",
        max_revisions: int = _DEFAULT_MAX_REVISIONS,
    ):
        self._store = store
        self._session_number = session_number
        self._xp_awarded_per_pc = xp_awarded_per_pc
        self._loot_awarded = tuple(loot_awarded)
        self._in_world_date = in_world_date
        self._raw_notes = raw_notes
        self._max_revisions = max(0, max_revisions)

    def load_campaign_context(self, ctx: agents.Context, node_input: str) -> str:
        """Snapshots the current Campaign Bible brief into workflow state."""
        state = self._store.load()
        ctx.state["campaign_brief"] = campaign_store.render_campaign_brief(state)
        ctx.state["session_number"] = (
            self._session_number
            if self._session_number is not None
            else state.next_session_number()
        )
        ctx.state["revision_count"] = 0
        ctx.state["revision_feedback"] = ""
        if self._raw_notes:
            ctx.state["raw_session_notes"] = self._raw_notes
        return node_input

    def refresh_brief_and_audit(
        self, ctx: agents.Context, node_input: str
    ) -> str:
        """Refreshes campaign_brief and deterministic audit after tool mutations."""
        state = self._store.load()
        audit_report = campaign_store.audit_continuity(state)
        ctx.state["campaign_brief"] = campaign_store.render_campaign_brief(state)
        ctx.state["deterministic_audit_json"] = audit_report.model_dump_json(
            indent=2
        )
        return node_input

    def evaluate_continuity_gate(
        self, ctx: agents.Context, node_input: Any
    ) -> adk_event.Event:
        """Routes back to session_author if continuity failed within retry cap."""
        raw_verdict = ctx.state.get("continuity_verdict") or node_input
        verdict = campaign_models.ContinuityAuditVerdict.model_validate(
            raw_verdict
        )
        revision_count = int(ctx.state.get("revision_count", 0))
        if not verdict.passed and revision_count < self._max_revisions:
            next_count = revision_count + 1
            ctx.state["revision_count"] = next_count
            feedback_lines = ["Blocking continuity issues found in draft:"]
            for issue in verdict.blocking_issues:
                feedback_lines.append(f"- {issue}")
            if verdict.revision_instructions:
                feedback_lines.append(
                    f"Revision instructions: {verdict.revision_instructions}"
                )
            feedback = "\n".join(feedback_lines)
            ctx.state["revision_feedback"] = feedback
            slog.info(
                "continuity_gate_revision_requested",
                revision=next_count,
                max_revisions=self._max_revisions,
                blocking_issues=verdict.blocking_issues,
            )
            return adk_event.Event(
                output=feedback,
                actions=event_actions.EventActions(route="revise"),
            )
        return adk_event.Event(
            output=_render_continuity_review_md(verdict),
            actions=event_actions.EventActions(route="approve"),
        )

    def finalize_campaign_bible(
        self, ctx: agents.Context, node_input: str
    ) -> str:
        """Exports Markdown Campaign Bible files and runs a continuity audit."""
        state = self._store.load()
        written_paths = self._store.export_markdown_bible(state)
        report = campaign_store.audit_continuity(state)
        ctx.state["artifact_paths"] = [str(path) for path in written_paths]
        ctx.state["continuity_warnings"] = len(report.issues)
        summary = str(ctx.state.get("worldbuilder_summary") or node_input).strip()
        footer_lines = [
            summary,
            "",
            "---",
            (
                f"Exported {len(written_paths)} Campaign Bible files to "
                f"`{self._store.bible_dir}`."
            ),
            f"Continuity audit issues: {len(report.issues)}.",
        ]
        return "\n".join(footer_lines).strip()

    def persist_session_prep(self, ctx: agents.Context, node_input: str) -> str:
        """Writes the completed session prep module and appends continuity notes."""
        state = self._store.load()
        session_number = int(
            ctx.state.get("session_number") or state.next_session_number()
        )
        module_md = str(ctx.state.get("session_module_md") or "").strip()
        review_md = str(node_input or "").strip()
        if not module_md:
            module_md = f"# Session {session_number}\n\n{review_md}"
            full_markdown = module_md
        elif review_md:
            full_markdown = f"{module_md}\n\n---\n\n{review_md}\n"
        else:
            full_markdown = module_md + "\n"

        title = _extract_heading_title(
            module_md, fallback=f"Session {session_number}"
        )
        prep_path = self._store.record_session_prep(
            session_number=session_number,
            title=title,
            markdown_content=full_markdown,
        )
        report = campaign_store.audit_continuity(self._store.load())
        ctx.state["artifact_paths"] = [str(prep_path)]
        ctx.state["continuity_warnings"] = len(report.issues)
        return full_markdown.strip()

    def persist_session_recap(self, ctx: agents.Context, node_input: Any) -> str:
        """Renders StructuredRecap deterministically and archives it to disk."""
        state = self._store.load()
        default_session = (
            state.current_session_number + 1
            if self._session_number is None
            else self._session_number
        )
        session_number = max(
            1, int(ctx.state.get("session_number") or default_session)
        )
        raw_recap = ctx.state.get("structured_recap") or node_input
        recap = campaign_models.StructuredRecap.model_validate(raw_recap)
        recap_md = _render_structured_recap_md(session_number, recap)

        dm_notes_parts = []
        if recap.dm_continuity_notes.strip():
            dm_notes_parts.append(recap.dm_continuity_notes.strip())
        if recap.off_screen_updates:
            dm_notes_parts.append(
                "Off-screen updates: " + "; ".join(recap.off_screen_updates)
            )

        recap_path = self._store.record_session_recap(
            session_number=session_number,
            title=recap.episode_title,
            player_recap=recap.player_recap,
            dm_notes="\n".join(dm_notes_parts),
            markdown_content=recap_md,
            xp_awarded_per_pc=self._xp_awarded_per_pc,
            loot_awarded=self._loot_awarded,
            hooks_for_next_session=recap.hooks_for_next_session,
            in_world_date=self._in_world_date,
        )
        report = campaign_store.audit_continuity(self._store.load())
        ctx.state["artifact_paths"] = [str(recap_path)]
        ctx.state["continuity_warnings"] = len(report.issues)
        return recap_md.strip()


def build_campaign_bootstrap_workflow(
    store: campaign_store.CampaignStore,
    model: base_llm.BaseLlm | str | ModelConfig,
    *,
    confirmation_handler: hitl.ConfirmationHandler | None = None,
    require_confirmation: bool = False,
    memory: memory_store.CampaignMemoryStore | None = None,
) -> workflow.Workflow:
    """Builds the ADK Workflow for generating and persisting a Campaign Bible."""
    config = _coerce_model_config(model)
    tools = dm_tools.DmToolBundle(store, memory=memory)
    nodes = _CampaignWorkflowNodes(store)
    hitl_cb = hitl.make_hitl_before_tool_callback(
        confirmation_handler=confirmation_handler,
        require_confirmation=require_confirmation,
    )
    worldbuilder = _make_worldbuilder_agent(
        config.author_model, tools, before_tool_callback=hitl_cb
    )
    load_node = workflow.FunctionNode(
        name="load_campaign_context",
        func=nodes.load_campaign_context,
    )
    finalize_node = workflow.FunctionNode(
        name="finalize_campaign_bible",
        func=nodes.finalize_campaign_bible,
    )
    return workflow.Workflow(
        name="campaign_bootstrap_workflow",
        edges=[(workflow.START, load_node, worldbuilder, finalize_node)],
    )


def build_session_prep_workflow(
    store: campaign_store.CampaignStore,
    model: base_llm.BaseLlm | str | ModelConfig,
    *,
    session_number: int | None = None,
    max_revisions: int = _DEFAULT_MAX_REVISIONS,
    confirmation_handler: hitl.ConfirmationHandler | None = None,
    require_confirmation: bool = False,
    memory: memory_store.CampaignMemoryStore | None = None,
) -> workflow.Workflow:
    """Builds the multi-agent ADK Workflow for 5e session prep with review loop."""
    config = _coerce_model_config(model)
    tools = dm_tools.DmToolBundle(store, memory=memory)
    nodes = _CampaignWorkflowNodes(
        store,
        session_number=session_number,
        max_revisions=max_revisions,
    )
    hitl_cb = hitl.make_hitl_before_tool_callback(
        confirmation_handler=confirmation_handler,
        require_confirmation=require_confirmation,
    )
    load_node = workflow.FunctionNode(
        name="load_campaign_context",
        func=nodes.load_campaign_context,
    )
    encounter_architect = _make_encounter_architect_agent(
        config.resolved_tool_model(), tools
    )
    session_author = _make_session_author_agent(
        config.author_model, tools, before_tool_callback=hitl_cb
    )
    refresh_node = workflow.FunctionNode(
        name="refresh_brief_and_audit",
        func=nodes.refresh_brief_and_audit,
    )
    continuity_reviewer = _make_continuity_reviewer_agent(
        config.resolved_tool_model()
    )
    gate_node = workflow.FunctionNode(
        name="evaluate_continuity_gate",
        func=nodes.evaluate_continuity_gate,
    )
    persist_node = workflow.FunctionNode(
        name="persist_session_prep",
        func=nodes.persist_session_prep,
    )
    return workflow.Workflow(
        name="session_prep_workflow",
        edges=[
            (
                workflow.START,
                load_node,
                encounter_architect,
                session_author,
                refresh_node,
                continuity_reviewer,
                gate_node,
            ),
            (gate_node, {"revise": session_author, "approve": persist_node}),
        ],
    )


def build_recap_workflow(
    store: campaign_store.CampaignStore,
    model: base_llm.BaseLlm | str | ModelConfig,
    *,
    raw_notes: str = "",
    session_number: int | None = None,
    xp_awarded_per_pc: int = 0,
    loot_awarded: Sequence[str] = (),
    in_world_date: str = "",
    confirmation_handler: hitl.ConfirmationHandler | None = None,
    require_confirmation: bool = False,
    memory: memory_store.CampaignMemoryStore | None = None,
) -> workflow.Workflow:
    """Builds the ADK Workflow for post-session mutations + structured recap."""
    config = _coerce_model_config(model)
    tools = dm_tools.DmToolBundle(store, memory=memory)
    nodes = _CampaignWorkflowNodes(
        store,
        session_number=session_number,
        xp_awarded_per_pc=xp_awarded_per_pc,
        loot_awarded=loot_awarded,
        in_world_date=in_world_date,
        raw_notes=raw_notes,
    )
    hitl_cb = hitl.make_hitl_before_tool_callback(
        confirmation_handler=confirmation_handler,
        require_confirmation=require_confirmation,
    )
    load_node = workflow.FunctionNode(
        name="load_campaign_context",
        func=nodes.load_campaign_context,
    )
    lorekeeper = _make_lorekeeper_updater_agent(
        config.author_model, tools, before_tool_callback=hitl_cb
    )
    refresh_node = workflow.FunctionNode(
        name="refresh_brief_and_audit",
        func=nodes.refresh_brief_and_audit,
    )
    recap_formatter = _make_recap_formatter_agent(config.resolved_tool_model())
    persist_node = workflow.FunctionNode(
        name="persist_session_recap",
        func=nodes.persist_session_recap,
    )
    return workflow.Workflow(
        name="session_recap_workflow",
        edges=[
            (
                workflow.START,
                load_node,
                lorekeeper,
                refresh_node,
                recap_formatter,
                persist_node,
            )
        ],
    )


def build_dm_coordinator_agent(
    store: campaign_store.CampaignStore,
    model: base_llm.BaseLlm | str | ModelConfig,
    *,
    confirmation_handler: hitl.ConfirmationHandler | None = None,
    require_confirmation: bool = False,
    memory: memory_store.CampaignMemoryStore | None = None,
) -> agents.LlmAgent:
    """Builds the interactive Head DM Coordinator with specialist sub-agents."""
    config = _coerce_model_config(model)
    tools = dm_tools.DmToolBundle(store, memory=memory)
    hitl_cb = hitl.make_hitl_before_tool_callback(
        confirmation_handler=confirmation_handler,
        require_confirmation=require_confirmation,
    )
    return agents.LlmAgent(
        name="dm_coordinator",
        model=config.author_model,
        description=(
            "Head Dungeon Master coordinator delegating to worldbuilding, "
            "encounter design, session authoring, and lorekeeper specialists."
        ),
        instruction=_COORDINATOR_INSTRUCTION,
        tools=[*tools.lore_read_tools(), *tools.dnd5e_mechanics_tools()],
        before_tool_callback=hitl_cb,
        sub_agents=[
            _make_worldbuilder_agent(
                config.author_model, tools, before_tool_callback=hitl_cb
            ),
            _make_encounter_architect_agent(
                config.resolved_tool_model(), tools
            ),
            _make_session_author_agent(
                config.author_model, tools, before_tool_callback=hitl_cb
            ),
            _make_lorekeeper_updater_agent(
                config.author_model, tools, before_tool_callback=hitl_cb
            ),
        ],
    )


def _extract_event_text(event: adk_event.Event) -> str:
    """Extracts concatenated non-thought text parts from an ADK event."""
    content = event.content
    if content is None or not content.parts:
        return ""
    chunks = [
        part.text for part in content.parts if part.text and not part.thought
    ]
    return "".join(chunks).strip()


class _TraceRecorder:
    """Records PII-redacted ADK events to OpenTelemetry spans, structlog, and JSONL."""

    def __init__(
        self,
        *,
        workflow_name: str,
        traces_dir: pathlib.Path | None,
        trace_callback: Callable[[str], None] | None = None,
        tracer_provider: TracerProvider | None = None,
    ):
        self._workflow_name = workflow_name
        self._traces_dir = traces_dir
        self._trace_callback = trace_callback
        self._tracer_provider = tracer_provider
        self._start_monotonic = time.monotonic()
        self._records: list[dict[str, Any]] = []
        self.tool_calls_count = 0
        self.total_tokens = 0

    def record_event(self, event: adk_event.Event) -> None:
        """Captures PII-scrubbed tool calls, responses, tokens, and OTel spans."""
        elapsed_ms = int((time.monotonic() - self._start_monotonic) * 1000)
        node_name = event.node_info.name if event.node_info is not None else ""
        author = event.author or ""

        tool_calls: list[dict[str, Any]] = []
        tool_responses: list[dict[str, Any]] = []
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.function_call is not None:
                    self.tool_calls_count += 1
                    safe_args = observability.redact_pii_value(
                        part.function_call.args or {}
                    )
                    call_entry = {
                        "name": part.function_call.name,
                        "args": safe_args,
                    }
                    tool_calls.append(call_entry)
                    with observability.traced_span(
                        f"tool.call.{part.function_call.name}",
                        attributes={
                            "workflow.name": self._workflow_name,
                            "agent.node": node_name or author,
                            "tool.name": part.function_call.name or "",
                            "tool.args": safe_args,
                        },
                        tracer_provider=self._tracer_provider,
                    ):
                        pass
                    self._emit_line(
                        f"[{elapsed_ms}ms] {node_name or author} -> tool "
                        f"{part.function_call.name}({safe_args})"
                    )
                if part.function_response is not None:
                    resp_payload = observability.redact_pii_value(
                        part.function_response.response or {}
                    )
                    ok_flag = resp_payload.get("ok", True)
                    tool_responses.append(
                        {
                            "name": part.function_response.name,
                            "ok": ok_flag,
                        }
                    )
                    if not ok_flag:
                        self._emit_line(
                            f"[{elapsed_ms}ms] {node_name or author} <- tool ERROR "
                            f"{part.function_response.name}: "
                            f'{resp_payload.get("error", "")}'
                        )

        usage = event.usage_metadata
        token_record: dict[str, int] = {}
        if usage is not None:
            prompt_tokens = int(usage.prompt_token_count or 0)
            cand_tokens = int(usage.candidates_token_count or 0)
            total = int(usage.total_token_count or (prompt_tokens + cand_tokens))
            self.total_tokens += total
            token_record = {
                "prompt_tokens": prompt_tokens,
                "candidate_tokens": cand_tokens,
                "total_tokens": total,
            }

        text_preview = observability.redact_pii_text(
            _extract_event_text(event)[:160]
        )
        if text_preview and not tool_calls and not tool_responses:
            self._emit_line(
                f"[{elapsed_ms}ms] {node_name or author}: {text_preview}"
            )

        self._records.append(
            {
                "timestamp_utc": (
                    datetime.datetime.now(datetime.UTC).isoformat()
                ),
                "elapsed_ms": elapsed_ms,
                "workflow": self._workflow_name,
                "node": node_name,
                "author": author,
                "tool_calls": tool_calls,
                "tool_responses": tool_responses,
                "usage": token_record,
                "text_preview": text_preview,
                **observability.current_trace_context(),
            }
        )

    def _emit_line(self, line: str) -> None:
        safe_line = observability.redact_pii_text(line)
        slog.info("workflow_event", workflow=self._workflow_name, detail=safe_line)
        if self._trace_callback is not None:
            self._trace_callback(safe_line)

    def flush(self) -> pathlib.Path | None:
        """Writes PII-redacted trace events to a JSONL file when traces_dir is set."""
        if self._traces_dir is None:
            return None
        self._traces_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now(datetime.UTC).strftime(
            "%Y%m%dT%H%M%S_%fZ"
        )
        trace_path = self._traces_dir / f"{self._workflow_name}_{stamp}.jsonl"
        lines = [json.dumps(item, default=str) for item in self._records]
        trace_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return trace_path


async def _run_workflow_async(
    wf: workflow.Workflow,
    prompt: str,
    *,
    terminal_node_name: str,
    before_state: campaign_models.CampaignState,
    active_store: campaign_store.CampaignStore,
    traces_dir: pathlib.Path | None,
    trace_callback: Callable[[str], None] | None = None,
    dry_run: bool = False,
    tracer_provider: TracerProvider | None = None,
    memory: memory_store.CampaignMemoryStore | None = None,
) -> WorkflowRunResult:
    """Executes an ADK Workflow via InMemoryRunner with OTel tracing & async memory."""
    recorder = _TraceRecorder(
        workflow_name=wf.name,
        traces_dir=traces_dir,
        trace_callback=trace_callback,
        tracer_provider=tracer_provider,
    )
    consolidator: memory_store.AsyncMemoryConsolidator | None = None
    if not dry_run:
        target_memory = memory or memory_store.build_memory_store(
            active_store.campaign_dir
        )
        consolidator = memory_store.AsyncMemoryConsolidator(target_memory)

    with observability.traced_span(
        f"workflow.{wf.name}",
        attributes={
            "workflow.name": wf.name,
            "workflow.dry_run": dry_run,
            "campaign.id": before_state.campaign_id,
        },
        tracer_provider=tracer_provider,
    ) as workflow_span:
        runner = runners.InMemoryRunner(node=wf, app_name=_APP_NAME)
        session = await runner.session_service.create_session(
            app_name=_APP_NAME,
            user_id=_DEFAULT_USER_ID,
        )
        message = types.Content(role="user", parts=[types.Part(text=prompt)])
        terminal_output = ""
        last_text = ""
        async for event in runner.run_async(
            user_id=_DEFAULT_USER_ID,
            session_id=session.id,
            new_message=message,
        ):
            recorder.record_event(event)
            node_info = event.node_info
            if (
                node_info is not None
                and node_info.name == terminal_node_name
                and event.output is not None
            ):
                terminal_output = str(event.output)
            event_text = _extract_event_text(event)
            if event_text:
                last_text = event_text

        final_session = await runner.session_service.get_session(
            app_name=_APP_NAME,
            user_id=_DEFAULT_USER_ID,
            session_id=session.id,
        )
        state_dict = final_session.state if final_session is not None else {}
        raw_paths = () if dry_run else state_dict.get("artifact_paths", [])
        artifact_paths = tuple(pathlib.Path(item) for item in raw_paths)
        warnings_count = int(state_dict.get("continuity_warnings", 0))
        revision_count = int(state_dict.get("revision_count", 0))
        after_state = active_store.load()
        state_diff = campaign_store.diff_campaign_states(
            before_state, after_state
        )

        if consolidator is not None:
            consolidator.schedule_consolidation(after_state)
            await consolidator.close()

        workflow_span.set_attribute(
            "workflow.tool_calls_count", recorder.tool_calls_count
        )
        workflow_span.set_attribute("workflow.revision_count", revision_count)
        workflow_span.set_attribute(
            "gen_ai.usage.total_tokens", recorder.total_tokens
        )
        trace_path = recorder.flush()

    return WorkflowRunResult(
        workflow_name=wf.name,
        final_output=terminal_output or last_text,
        artifact_paths=artifact_paths,
        continuity_warnings=warnings_count,
        state_diff=state_diff,
        trace_path=trace_path,
        tool_calls_count=recorder.tool_calls_count,
        revision_count=revision_count,
        total_tokens=recorder.total_tokens,
        dry_run=dry_run,
    )


async def run_campaign_bootstrap_async(
    store: campaign_store.CampaignStore,
    model: base_llm.BaseLlm | str | ModelConfig,
    *,
    prompt: str = "",
    dry_run: bool = False,
    save_trace: bool = True,
    trace_callback: Callable[[str], None] | None = None,
    confirmation_handler: hitl.ConfirmationHandler | None = None,
    require_confirmation: bool = False,
    tracer_provider: TracerProvider | None = None,
    memory: memory_store.CampaignMemoryStore | None = None,
) -> WorkflowRunResult:
    """Runs the Campaign Bootstrap workflow asynchronously."""
    before_state = store.load()
    user_prompt = prompt.strip() or (
        f'Bootstrap the Campaign Bible for "{before_state.title}" '
        f'(setting: {before_state.setting_name or "original"}, '
        f"tone: {before_state.tone}, "
        f'premise: {before_state.premise or "classic 5e frontier adventure"}).'
    )
    if dry_run:
        with tempfile.TemporaryDirectory() as tmp_dir:
            staged = store.clone_to_staging(tmp_dir)
            wf = build_campaign_bootstrap_workflow(
                staged,
                model,
                confirmation_handler=confirmation_handler,
                require_confirmation=require_confirmation,
            )
            return await _run_workflow_async(
                wf,
                user_prompt,
                terminal_node_name="finalize_campaign_bible",
                before_state=before_state,
                active_store=staged,
                traces_dir=None,
                trace_callback=trace_callback,
                dry_run=True,
                tracer_provider=tracer_provider,
            )

    store.create_snapshot(label="pre_bootstrap")
    wf = build_campaign_bootstrap_workflow(
        store,
        model,
        confirmation_handler=confirmation_handler,
        require_confirmation=require_confirmation,
        memory=memory,
    )
    return await _run_workflow_async(
        wf,
        user_prompt,
        terminal_node_name="finalize_campaign_bible",
        before_state=before_state,
        active_store=store,
        traces_dir=store.traces_dir if save_trace else None,
        trace_callback=trace_callback,
        dry_run=False,
        tracer_provider=tracer_provider,
        memory=memory,
    )


def run_campaign_bootstrap(
    store: campaign_store.CampaignStore,
    model: base_llm.BaseLlm | str | ModelConfig,
    *,
    prompt: str = "",
    dry_run: bool = False,
    save_trace: bool = True,
    trace_callback: Callable[[str], None] | None = None,
    confirmation_handler: hitl.ConfirmationHandler | None = None,
    require_confirmation: bool = False,
    tracer_provider: TracerProvider | None = None,
    memory: memory_store.CampaignMemoryStore | None = None,
) -> WorkflowRunResult:
    """Synchronous wrapper for running the Campaign Bootstrap workflow."""
    return asyncio.run(
        run_campaign_bootstrap_async(
            store,
            model,
            prompt=prompt,
            dry_run=dry_run,
            save_trace=save_trace,
            trace_callback=trace_callback,
            confirmation_handler=confirmation_handler,
            require_confirmation=require_confirmation,
            tracer_provider=tracer_provider,
            memory=memory,
        )
    )


async def run_session_prep_async(
    store: campaign_store.CampaignStore,
    model: base_llm.BaseLlm | str | ModelConfig,
    *,
    focus: str = "",
    session_number: int | None = None,
    max_revisions: int = _DEFAULT_MAX_REVISIONS,
    dry_run: bool = False,
    save_trace: bool = True,
    trace_callback: Callable[[str], None] | None = None,
    confirmation_handler: hitl.ConfirmationHandler | None = None,
    require_confirmation: bool = False,
    tracer_provider: TracerProvider | None = None,
    memory: memory_store.CampaignMemoryStore | None = None,
) -> WorkflowRunResult:
    """Runs the multi-agent Session Prep workflow asynchronously."""
    before_state = store.load()
    target_session = (
        session_number
        if session_number is not None
        else before_state.next_session_number()
    )
    focus_clause = (
        f" Session focus / DM direction: {focus.strip()}"
        if focus.strip()
        else " Build naturally on open quests, recent hooks, and active clocks."
    )
    user_prompt = (
        f'Prepare Session {target_session} for "{before_state.title}" using D&D '
        f"5e (2014 / SRD 5.1) rules.{focus_clause}"
    )
    if dry_run:
        with tempfile.TemporaryDirectory() as tmp_dir:
            staged = store.clone_to_staging(tmp_dir)
            wf = build_session_prep_workflow(
                staged,
                model,
                session_number=target_session,
                max_revisions=max_revisions,
                confirmation_handler=confirmation_handler,
                require_confirmation=require_confirmation,
            )
            return await _run_workflow_async(
                wf,
                user_prompt,
                terminal_node_name="persist_session_prep",
                before_state=before_state,
                active_store=staged,
                traces_dir=None,
                trace_callback=trace_callback,
                dry_run=True,
                tracer_provider=tracer_provider,
            )

    store.create_snapshot(label=f"pre_prep_s{target_session}")
    wf = build_session_prep_workflow(
        store,
        model,
        session_number=target_session,
        max_revisions=max_revisions,
        confirmation_handler=confirmation_handler,
        require_confirmation=require_confirmation,
        memory=memory,
    )
    return await _run_workflow_async(
        wf,
        user_prompt,
        terminal_node_name="persist_session_prep",
        before_state=before_state,
        active_store=store,
        traces_dir=store.traces_dir if save_trace else None,
        trace_callback=trace_callback,
        dry_run=False,
        tracer_provider=tracer_provider,
        memory=memory,
    )


def run_session_prep(
    store: campaign_store.CampaignStore,
    model: base_llm.BaseLlm | str | ModelConfig,
    *,
    focus: str = "",
    session_number: int | None = None,
    max_revisions: int = _DEFAULT_MAX_REVISIONS,
    dry_run: bool = False,
    save_trace: bool = True,
    trace_callback: Callable[[str], None] | None = None,
    confirmation_handler: hitl.ConfirmationHandler | None = None,
    require_confirmation: bool = False,
    tracer_provider: TracerProvider | None = None,
    memory: memory_store.CampaignMemoryStore | None = None,
) -> WorkflowRunResult:
    """Synchronous wrapper for running the multi-agent Session Prep workflow."""
    return asyncio.run(
        run_session_prep_async(
            store,
            model,
            focus=focus,
            session_number=session_number,
            max_revisions=max_revisions,
            dry_run=dry_run,
            save_trace=save_trace,
            trace_callback=trace_callback,
            confirmation_handler=confirmation_handler,
            require_confirmation=require_confirmation,
            tracer_provider=tracer_provider,
            memory=memory,
        )
    )


async def run_session_recap_async(
    store: campaign_store.CampaignStore,
    model: base_llm.BaseLlm | str | ModelConfig,
    *,
    raw_notes: str,
    session_number: int | None = None,
    xp_awarded_per_pc: int = 0,
    loot_awarded: Sequence[str] = (),
    in_world_date: str = "",
    dry_run: bool = False,
    save_trace: bool = True,
    trace_callback: Callable[[str], None] | None = None,
    confirmation_handler: hitl.ConfirmationHandler | None = None,
    require_confirmation: bool = False,
    tracer_provider: TracerProvider | None = None,
    memory: memory_store.CampaignMemoryStore | None = None,
) -> WorkflowRunResult:
    """Runs the post-session Lorekeeper recap & continuity workflow."""
    before_state = store.load()
    target_session = (
        session_number
        if session_number is not None
        else max(1, before_state.current_session_number + 1)
    )
    cleaned_notes = raw_notes.strip()
    user_prompt = (
        f"Process the following post-session DM notes for Session "
        f'{target_session} of "{before_state.title}", update the Campaign Bible '
        f"via tools, and produce the recap:\n\n{cleaned_notes}"
    )
    if dry_run:
        with tempfile.TemporaryDirectory() as tmp_dir:
            staged = store.clone_to_staging(tmp_dir)
            wf = build_recap_workflow(
                staged,
                model,
                raw_notes=cleaned_notes,
                session_number=target_session,
                xp_awarded_per_pc=xp_awarded_per_pc,
                loot_awarded=loot_awarded,
                in_world_date=in_world_date,
                confirmation_handler=confirmation_handler,
                require_confirmation=require_confirmation,
            )
            return await _run_workflow_async(
                wf,
                user_prompt,
                terminal_node_name="persist_session_recap",
                before_state=before_state,
                active_store=staged,
                traces_dir=None,
                trace_callback=trace_callback,
                dry_run=True,
                tracer_provider=tracer_provider,
            )

    store.create_snapshot(label=f"pre_recap_s{target_session}")
    wf = build_recap_workflow(
        store,
        model,
        raw_notes=cleaned_notes,
        session_number=target_session,
        xp_awarded_per_pc=xp_awarded_per_pc,
        loot_awarded=loot_awarded,
        in_world_date=in_world_date,
        confirmation_handler=confirmation_handler,
        require_confirmation=require_confirmation,
        memory=memory,
    )
    return await _run_workflow_async(
        wf,
        user_prompt,
        terminal_node_name="persist_session_recap",
        before_state=before_state,
        active_store=store,
        traces_dir=store.traces_dir if save_trace else None,
        trace_callback=trace_callback,
        dry_run=False,
        tracer_provider=tracer_provider,
        memory=memory,
    )


def run_session_recap(
    store: campaign_store.CampaignStore,
    model: base_llm.BaseLlm | str | ModelConfig,
    *,
    raw_notes: str,
    session_number: int | None = None,
    xp_awarded_per_pc: int = 0,
    loot_awarded: Sequence[str] = (),
    in_world_date: str = "",
    dry_run: bool = False,
    save_trace: bool = True,
    trace_callback: Callable[[str], None] | None = None,
    confirmation_handler: hitl.ConfirmationHandler | None = None,
    require_confirmation: bool = False,
    tracer_provider: TracerProvider | None = None,
    memory: memory_store.CampaignMemoryStore | None = None,
) -> WorkflowRunResult:
    """Synchronous wrapper for the post-session recap & continuity workflow."""
    return asyncio.run(
        run_session_recap_async(
            store,
            model,
            raw_notes=raw_notes,
            session_number=session_number,
            xp_awarded_per_pc=xp_awarded_per_pc,
            loot_awarded=loot_awarded,
            in_world_date=in_world_date,
            dry_run=dry_run,
            save_trace=save_trace,
            trace_callback=trace_callback,
            confirmation_handler=confirmation_handler,
            require_confirmation=require_confirmation,
            tracer_provider=tracer_provider,
            memory=memory,
        )
    )


class DmChatSession:
    """Multi-turn interactive DM session with HITL, OTel, and background memory."""

    def __init__(
        self,
        store: campaign_store.CampaignStore,
        model: base_llm.BaseLlm | str | ModelConfig,
        *,
        trace_callback: Callable[[str], None] | None = None,
        confirmation_handler: hitl.ConfirmationHandler | None = None,
        require_confirmation: bool = False,
        tracer_provider: TracerProvider | None = None,
        memory: memory_store.CampaignMemoryStore | None = None,
    ):
        self.store = store
        self._trace_callback = trace_callback
        self._tracer_provider = tracer_provider
        self._memory = memory or memory_store.build_memory_store(
            store.campaign_dir
        )
        self._consolidator = memory_store.AsyncMemoryConsolidator(self._memory)
        coordinator = build_dm_coordinator_agent(
            store,
            model,
            confirmation_handler=confirmation_handler,
            require_confirmation=require_confirmation,
            memory=self._memory,
        )
        self._runner = runners.InMemoryRunner(
            agent=coordinator, app_name=_APP_NAME
        )
        self._session_id: str | None = None

    async def send_async(self, user_message: str) -> str:
        """Sends one turn to the DM coordinator and queues async memory refresh."""
        if self._session_id is None:
            session = await self._runner.session_service.create_session(
                app_name=_APP_NAME,
                user_id=_DEFAULT_USER_ID,
            )
            self._session_id = session.id

        recorder = _TraceRecorder(
            workflow_name="dm_chat_turn",
            traces_dir=None,
            trace_callback=self._trace_callback,
            tracer_provider=self._tracer_provider,
        )
        content = types.Content(
            role="user", parts=[types.Part(text=user_message.strip())]
        )
        final_text = ""
        with observability.traced_span(
            "chat.turn",
            attributes={"session.id": self._session_id},
            tracer_provider=self._tracer_provider,
        ):
            async for event in self._runner.run_async(
                user_id=_DEFAULT_USER_ID,
                session_id=self._session_id,
                new_message=content,
            ):
                recorder.record_event(event)
                text = _extract_event_text(event)
                if text:
                    final_text = text

        if self.store.exists():
            self._consolidator.schedule_consolidation(self.store.load())
        return final_text

    async def close_async(self) -> None:
        """Flushes pending background memory indexing tasks cleanly."""
        await self._consolidator.close()
