"""Standalone CLI entrypoint for the Automated D&D 5e Dungeon Master demo."""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import logging
import pathlib
import sys
from collections.abc import Callable, Sequence

from google.adk.models import base_llm

from automated_dungeon_master import (
    campaign_store,
    dm_agents,
    dm_tools,
    dnd5e_rules,
    hitl,
    llm_factory,
    memory_store,
    observability,
)

logger = logging.getLogger(__name__)


class CliUsageError(ValueError):
    """Raised when required CLI options for a subcommand are missing or invalid."""


@dataclasses.dataclass(frozen=True)
class CliOptions:
    """Validated CLI invocation options passed to business logic."""

    command: str
    campaign_dir: pathlib.Path | None = None
    campaign_title: str = "Shattered Coast Chronicles"
    setting_name: str = ""
    premise: str = ""
    tone: str = "heroic fantasy"
    party_size: int = 4
    party_level: int = 3
    generate: bool = False
    overwrite: bool = False
    focus: str = ""
    session_number: int = 0
    max_revisions: int = 2
    notes: str = ""
    notes_file: pathlib.Path | None = None
    xp_awarded: int = 0
    loot: tuple[str, ...] = ()
    in_world_date: str = ""
    monsters: str = ""
    party_levels: str = ""
    snapshot_file: pathlib.Path | None = None
    model_name: str = llm_factory.DEFAULT_DEMO_MODEL
    author_model_name: str = ""
    tool_model_name: str = ""
    backend: llm_factory.ModelBackend = llm_factory.ModelBackend.DEMO
    dry_run: bool = False
    verbose: bool = False
    require_confirmation: bool = False
    query: str = ""
    top_k: int = 5


def _require_campaign_dir(options: CliOptions) -> pathlib.Path:
    if options.campaign_dir is None:
        raise CliUsageError(
            f"--campaign-dir is required for command {options.command!r}."
        )
    return options.campaign_dir


def _resolve_model_config(
    options: CliOptions,
    model_override: base_llm.BaseLlm | str | dm_agents.ModelConfig | None,
) -> dm_agents.ModelConfig:
    """Resolves per-role ModelConfig from override or CLI options."""
    if model_override is not None:
        if isinstance(model_override, dm_agents.ModelConfig):
            return model_override
        return dm_agents.ModelConfig(author_model=model_override)

    default_name = options.model_name
    if (
        options.backend != llm_factory.ModelBackend.DEMO
        and default_name == llm_factory.DEFAULT_DEMO_MODEL
    ):
        default_name = llm_factory.DEFAULT_GEMINI_MODEL

    author_name = options.author_model_name.strip() or default_name
    tool_name = options.tool_model_name.strip() or default_name
    author_llm = llm_factory.build_model(
        model_name=author_name,
        backend=options.backend,
    )
    if tool_name == author_name:
        return dm_agents.ModelConfig(author_model=author_llm)
    tool_llm = llm_factory.build_model(
        model_name=tool_name,
        backend=options.backend,
    )
    return dm_agents.ModelConfig(author_model=author_llm, tool_model=tool_llm)


def _format_encounter_evaluation(
    evaluation: dnd5e_rules.EncounterEvaluation,
) -> str:
    """Formats an EncounterEvaluation into a readable terminal table."""
    lines = [
        "=== D&D 5e (2014) Encounter Evaluation ===",
        f"Party Levels: {evaluation.party_levels}",
        (
            f'Thresholds: Easy {evaluation.party_thresholds["easy"]} | '
            f'Medium {evaluation.party_thresholds["medium"]} | '
            f'Hard {evaluation.party_thresholds["hard"]} | '
            f'Deadly {evaluation.party_thresholds["deadly"]} XP'
        ),
        "Monsters:",
    ]
    for spec in evaluation.monsters:
        lines.append(
            f"  - {spec.count}x {spec.name} (CR {spec.challenge_rating}, "
            f"{spec.xp_each} XP each)"
        )
    lines.extend(
        [
            f"Raw XP: {evaluation.raw_xp} ({evaluation.xp_per_pc} XP per PC)",
            f"Multiplier: x{evaluation.multiplier:g}",
            f"Adjusted XP: {evaluation.adjusted_xp}",
            f"Difficulty: {evaluation.difficulty.value.upper()}",
            (
                f"Daily Budget Share: {evaluation.daily_budget_percent:.1f}% "
                f"of {evaluation.daily_budget_xp} XP"
            ),
        ]
    )
    if evaluation.warnings:
        lines.append("Tactical Warnings:")
        for warning in evaluation.warnings:
            lines.append(f"  ! {warning}")
    return "\n".join(lines)


def _format_workflow_footer(result: dm_agents.WorkflowRunResult) -> str:
    """Formats run metrics, artifacts, and Campaign Bible diff for the CLI."""
    header = (
        "=== Workflow Summary [DRY RUN — no campaign files modified] ==="
        if result.dry_run
        else "=== Workflow Summary ==="
    )
    lines = [
        "",
        header,
        (
            f"Workflow: {result.workflow_name} | Tool Calls: "
            f"{result.tool_calls_count} | Revisions: {result.revision_count} | "
            f"Continuity Alerts: {result.continuity_warnings}"
        ),
    ]
    if result.total_tokens:
        lines.append(f"Tokens Reported: {result.total_tokens}")
    if result.artifact_paths:
        lines.append(f"Primary Artifact: {result.artifact_paths[0]}")
    if result.trace_path is not None:
        lines.append(f"Execution Trace: {result.trace_path}")
    if result.state_diff.has_changes:
        lines.append("Campaign Bible Diff:")
        for change in result.state_diff.changes:
            lines.append(f"  * {change}")
    else:
        lines.append("Campaign Bible Diff: (no state changes)")
    return "\n".join(lines)


def run_chat_repl(
    chat_session: dm_agents.DmChatSession,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> None:
    """Runs an interactive multi-turn DM chat loop until 'exit'/'quit'/EOF."""
    output_fn(
        'Automated Dungeon Master chat ready. Type "exit" or "quit" to leave.'
    )

    async def _loop() -> None:
        try:
            while True:
                try:
                    user_text = input_fn("\nDM> ").strip()
                except EOFError:
                    output_fn("\nEnding DM session.")
                    return
                if not user_text:
                    continue
                if user_text.lower() in ("exit", "quit", "/quit", "/exit"):
                    output_fn("Ending DM session.")
                    return
                reply = await chat_session.send_async(user_text)
                output_fn(f"\n{reply}")
        finally:
            await chat_session.close_async()

    asyncio.run(_loop())


def run_cli(
    options: CliOptions,
    *,
    model_override: (
        base_llm.BaseLlm | str | dm_agents.ModelConfig | None
    ) = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> str:
    """Dispatches the requested CLI command and returns its primary output text."""
    logger.info("Executing dm_cli command=%s", options.command)
    trace_cb = output_fn if options.verbose else None

    if options.command == "encounter":
        if not options.monsters.strip():
            raise CliUsageError(
                "--monsters is required for encounter "
                '(e.g. --monsters "goblin:4,bugbear:1").'
            )
        if options.party_levels.strip():
            levels = dm_tools.parse_party_levels_csv(options.party_levels)
        elif options.campaign_dir is not None:
            levels = (
                campaign_store.CampaignStore(options.campaign_dir)
                .load()
                .party_levels()
            )
        else:
            raise CliUsageError(
                "Provide either --party-levels or --campaign-dir for encounter."
            )
        specs = dm_tools.parse_monsters_spec(options.monsters)
        evaluation = dnd5e_rules.evaluate_encounter(levels, specs)
        rendered = _format_encounter_evaluation(evaluation)
        output_fn(rendered)
        return rendered

    campaign_dir = _require_campaign_dir(options)
    store = campaign_store.CampaignStore(campaign_dir)
    confirm_handler = (
        hitl.make_cli_confirmation_handler(
            input_fn=input_fn, output_fn=output_fn
        )
        if options.require_confirmation
        else None
    )

    if options.command == "search":
        if not options.query.strip():
            raise CliUsageError("--query is required for search.")
        mem = memory_store.build_memory_store(campaign_dir)
        hits = mem.semantic_search(options.query, top_k=options.top_k)
        if not hits and store.exists():
            mem.index_campaign_state(store.load())
            hits = mem.semantic_search(options.query, top_k=options.top_k)
        if not hits:
            summary = f"No semantic memory matches for {options.query!r}."
        else:
            lines = [f"=== Semantic Memory Hits for {options.query!r} ==="]
            for hit in hits:
                lines.append(
                    f"- [{hit.entity_type}] {hit.title} (score={hit.score:.3f}): "
                    f"{hit.snippet}"
                )
            summary = "\n".join(lines)
        output_fn(summary)
        return summary

    if options.command == "init":
        state = store.create_campaign(
            title=options.campaign_title,
            setting_name=options.setting_name,
            premise=options.premise,
            tone=options.tone,
            party_size=options.party_size,
            party_level=options.party_level,
            overwrite=options.overwrite,
        )
        if options.generate:
            result = dm_agents.run_campaign_bootstrap(
                store,
                _resolve_model_config(options, model_override),
                dry_run=options.dry_run,
                trace_callback=trace_cb,
                confirmation_handler=confirm_handler,
                require_confirmation=options.require_confirmation,
            )
            output_fn(result.final_output)
            output_fn(_format_workflow_footer(result))
            return result.final_output
        summary = (
            f'Initialized campaign "{state.title}" at {store.state_path}\n'
            f"Exported Campaign Bible Markdown vault to {store.bible_dir}"
        )
        output_fn(summary)
        return summary

    if options.command == "status":
        brief = campaign_store.render_campaign_brief(store.load())
        output_fn(brief)
        return brief

    if options.command == "export":
        paths = store.export_markdown_bible()
        summary = (
            f"Exported {len(paths)} Campaign Bible Markdown files to "
            f"{store.bible_dir}"
        )
        output_fn(summary)
        return summary

    if options.command == "rollback":
        target_snapshot = options.snapshot_file
        if target_snapshot is None:
            snapshots = store.list_snapshots()
            if not snapshots:
                raise CliUsageError(
                    f"No history snapshots found in {store.history_dir}."
                )
            target_snapshot = snapshots[-1]
        restored = store.rollback_to_snapshot(target_snapshot)
        summary = (
            f'Rolled back "{restored.title}" to snapshot {target_snapshot} '
            f"(session={restored.current_session_number})."
        )
        output_fn(summary)
        return summary

    if options.command == "prep":
        session_override = options.session_number or None
        result = dm_agents.run_session_prep(
            store,
            _resolve_model_config(options, model_override),
            focus=options.focus,
            session_number=session_override,
            max_revisions=options.max_revisions,
            dry_run=options.dry_run,
            trace_callback=trace_cb,
            confirmation_handler=confirm_handler,
            require_confirmation=options.require_confirmation,
        )
        output_fn(result.final_output)
        output_fn(_format_workflow_footer(result))
        return result.final_output

    if options.command == "recap":
        raw_notes = options.notes.strip()
        if options.notes_file is not None:
            raw_notes = options.notes_file.read_text(encoding="utf-8").strip()
        if not raw_notes:
            raise CliUsageError(
                "Provide --notes or --notes-file when running recap."
            )
        session_override = options.session_number or None
        result = dm_agents.run_session_recap(
            store,
            _resolve_model_config(options, model_override),
            raw_notes=raw_notes,
            session_number=session_override,
            xp_awarded_per_pc=options.xp_awarded,
            loot_awarded=options.loot,
            in_world_date=options.in_world_date,
            dry_run=options.dry_run,
            trace_callback=trace_cb,
            confirmation_handler=confirm_handler,
            require_confirmation=options.require_confirmation,
        )
        output_fn(result.final_output)
        output_fn(_format_workflow_footer(result))
        return result.final_output

    if options.command == "chat":
        chat_session = dm_agents.DmChatSession(
            store,
            _resolve_model_config(options, model_override),
            trace_callback=trace_cb,
            confirmation_handler=confirm_handler,
            require_confirmation=options.require_confirmation,
        )
        run_chat_repl(chat_session, input_fn=input_fn, output_fn=output_fn)
        return "Chat session ended."

    raise CliUsageError(f"Unsupported command: {options.command!r}.")


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backend",
        choices=[item.value for item in llm_factory.ModelBackend],
        default=llm_factory.ModelBackend.DEMO.value,
        help=(
            "LLM backend: 'demo' (offline synthetic mock, default), "
            "'gemini_api' (requires GOOGLE_API_KEY), or 'vertex_ai'."
        ),
    )
    parser.add_argument(
        "--model",
        default=llm_factory.DEFAULT_DEMO_MODEL,
        help=(
            "Default model name (defaults to 'synthetic-dm-demo' for demo, or "
            "'gemini-2.5-flash' for live backends)."
        ),
    )
    parser.add_argument(
        "--author-model",
        default="",
        help="Optional model override for authoring agents.",
    )
    parser.add_argument(
        "--tool-model",
        default="",
        help="Optional model override for mechanics and audit agents.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Stream live ADK node transitions and tool calls to stdout.",
    )
    parser.add_argument(
        "--require-confirmation",
        action="store_true",
        help=(
            "Prompt for human-in-the-loop [y/N] confirmation before high-stakes "
            "Campaign Bible mutations."
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    """Constructs the argument parser for all Automated DM subcommands."""
    parser = argparse.ArgumentParser(
        prog="dm-cli",
        description=(
            "Automated Dungeon Master — D&D 5e (SRD 5.1) multi-agent CLI "
            "powered by Google ADK."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # init
    init_p = subparsers.add_parser(
        "init", help="Initialize a new campaign directory and optional world."
    )
    init_p.add_argument("--campaign-dir", type=pathlib.Path, required=True)
    init_p.add_argument("--title", default="Shattered Coast Chronicles")
    init_p.add_argument("--setting-name", default="")
    init_p.add_argument("--premise", default="")
    init_p.add_argument("--tone", default="heroic fantasy")
    init_p.add_argument("--party-size", type=int, default=4)
    init_p.add_argument("--party-level", type=int, default=3)
    init_p.add_argument(
        "--generate",
        action="store_true",
        help="Run the Worldbuilder ADK workflow after creating campaign.json.",
    )
    init_p.add_argument("--overwrite", action="store_true")
    init_p.add_argument("--dry-run", action="store_true")
    _add_model_args(init_p)

    # prep
    prep_p = subparsers.add_parser(
        "prep", help="Author the next session module with continuity review."
    )
    prep_p.add_argument("--campaign-dir", type=pathlib.Path, required=True)
    prep_p.add_argument("--focus", default="")
    prep_p.add_argument("--session-number", type=int, default=0)
    prep_p.add_argument("--max-revisions", type=int, default=2)
    prep_p.add_argument("--dry-run", action="store_true")
    _add_model_args(prep_p)

    # recap
    recap_p = subparsers.add_parser(
        "recap", help="Ingest post-session notes and evolve the Campaign Bible."
    )
    recap_p.add_argument("--campaign-dir", type=pathlib.Path, required=True)
    recap_p.add_argument("--notes", default="")
    recap_p.add_argument("--notes-file", type=pathlib.Path, default=None)
    recap_p.add_argument("--session-number", type=int, default=0)
    recap_p.add_argument("--xp-awarded", type=int, default=0)
    recap_p.add_argument(
        "--loot",
        default="",
        help="Comma-separated notable loot items awarded.",
    )
    recap_p.add_argument("--in-world-date", default="")
    recap_p.add_argument("--dry-run", action="store_true")
    _add_model_args(recap_p)

    # chat
    chat_p = subparsers.add_parser(
        "chat", help="Launch interactive multi-turn DM co-pilot REPL."
    )
    chat_p.add_argument("--campaign-dir", type=pathlib.Path, required=True)
    _add_model_args(chat_p)

    # status
    status_p = subparsers.add_parser(
        "status", help="Display Campaign Bible brief and continuity audit."
    )
    status_p.add_argument("--campaign-dir", type=pathlib.Path, required=True)

    # export
    export_p = subparsers.add_parser(
        "export", help="Regenerate Obsidian-friendly bible/*.md files."
    )
    export_p.add_argument("--campaign-dir", type=pathlib.Path, required=True)

    # rollback
    rollback_p = subparsers.add_parser(
        "rollback", help="Restore campaign.json from a saved snapshot."
    )
    rollback_p.add_argument("--campaign-dir", type=pathlib.Path, required=True)
    rollback_p.add_argument("--snapshot-file", type=pathlib.Path, default=None)

    # encounter
    enc_p = subparsers.add_parser(
        "encounter", help="Run offline deterministic 5e encounter XP math."
    )
    enc_p.add_argument("--monsters", required=True)
    enc_p.add_argument("--party-levels", default="")
    enc_p.add_argument("--campaign-dir", type=pathlib.Path, default=None)

    # search
    search_p = subparsers.add_parser(
        "search",
        help="Query the semantic vector / Vertex AI Search campaign memory store.",
    )
    search_p.add_argument("--campaign-dir", type=pathlib.Path, required=True)
    search_p.add_argument("--query", required=True)
    search_p.add_argument("--top-k", type=int, default=5)

    return parser


def parse_args(argv: Sequence[str] | None = None) -> CliOptions:
    """Parses argv into a strongly typed CliOptions instance."""
    args = build_parser().parse_args(argv)
    loot_raw = getattr(args, "loot", "")
    loot_items = tuple(
        item.strip() for item in loot_raw.split(",") if item.strip()
    )
    backend_str = getattr(args, "backend", llm_factory.ModelBackend.DEMO.value)
    return CliOptions(
        command=args.command,
        campaign_dir=getattr(args, "campaign_dir", None),
        campaign_title=getattr(args, "title", "Shattered Coast Chronicles"),
        setting_name=getattr(args, "setting_name", ""),
        premise=getattr(args, "premise", ""),
        tone=getattr(args, "tone", "heroic fantasy"),
        party_size=getattr(args, "party_size", 4),
        party_level=getattr(args, "party_level", 3),
        generate=getattr(args, "generate", False),
        overwrite=getattr(args, "overwrite", False),
        focus=getattr(args, "focus", ""),
        session_number=getattr(args, "session_number", 0),
        max_revisions=getattr(args, "max_revisions", 2),
        notes=getattr(args, "notes", ""),
        notes_file=getattr(args, "notes_file", None),
        xp_awarded=getattr(args, "xp_awarded", 0),
        loot=loot_items,
        in_world_date=getattr(args, "in_world_date", ""),
        monsters=getattr(args, "monsters", ""),
        party_levels=getattr(args, "party_levels", ""),
        snapshot_file=getattr(args, "snapshot_file", None),
        model_name=getattr(args, "model", llm_factory.DEFAULT_DEMO_MODEL),
        author_model_name=getattr(args, "author_model", ""),
        tool_model_name=getattr(args, "tool_model", ""),
        backend=llm_factory.ModelBackend(backend_str),
        dry_run=getattr(args, "dry_run", False),
        verbose=getattr(args, "verbose", False),
        require_confirmation=getattr(args, "require_confirmation", False),
        query=getattr(args, "query", ""),
        top_k=getattr(args, "top_k", 5),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI main function returning a POSIX exit code."""
    observability.configure_observability(log_level=logging.WARNING)
    try:
        options = parse_args(argv)
        run_cli(options)
    except (CliUsageError, RuntimeError, FileNotFoundError, FileExistsError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
