"""Persistent Campaign Bible storage, continuity auditing, and Markdown export."""

from __future__ import annotations

import contextlib
import datetime
import logging
import os
import pathlib
import tempfile
import threading
from collections.abc import Iterator, Sequence

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

from automated_dungeon_master import campaign_models, dnd5e_rules

logger = logging.getLogger(__name__)

CAMPAIGN_JSON_FILENAME = "campaign.json"
BIBLE_DIRNAME = "bible"
SESSIONS_DIRNAME = "sessions"
HISTORY_DIRNAME = "history"
TRACES_DIRNAME = "traces"
_LOCK_FILENAME = ".campaign.lock"
_DEFAULT_MAX_SNAPSHOTS = 25


def _write_text_atomic(target_path: pathlib.Path, content: str) -> None:
    """Writes UTF-8 text atomically to target_path via a sibling temp file."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target_path.parent),
        prefix=f".{target_path.name}.",
        suffix=".tmp",
    )
    tmp_path = pathlib.Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _merge_unique(
    existing: Sequence[str],
    additions: Sequence[str],
) -> list[str]:
    """Returns existing items plus any non-empty new items in order."""
    merged = list(existing)
    seen = set(existing)
    for raw_item in additions:
        cleaned = raw_item.strip()
        if cleaned and cleaned not in seen:
            merged.append(cleaned)
            seen.add(cleaned)
    return merged


def _format_clock(progress: int, maximum: int) -> str:
    """Renders an ASCII faction progress clock such as '[###---] 3/6'."""
    clamped = max(0, min(progress, maximum))
    filled = "#" * clamped
    empty = "-" * (maximum - clamped)
    return f"[{filled}{empty}] {clamped}/{maximum}"


def diff_campaign_states(
    before: campaign_models.CampaignState,
    after: campaign_models.CampaignState,
) -> campaign_models.StateDiffSummary:
    """Computes a human-readable diff between two CampaignState snapshots."""
    changes: list[str] = []

    scalar_fields = (
        ("setting_name", "Setting"),
        ("premise", "Premise"),
        ("tone", "Tone"),
        ("central_tension", "Central Tension"),
        ("current_in_world_date", "In-World Date"),
        ("current_location_id", "Party Location"),
        ("current_session_number", "Current Session"),
    )
    for attr_name, label in scalar_fields:
        old_val = getattr(before, attr_name)
        new_val = getattr(after, attr_name)
        if old_val != new_val:
            changes.append(f"{label}: {old_val!r} -> {new_val!r}")

    if before.party != after.party:
        before_names = {member.name: member for member in before.party}
        for member in after.party:
            prior = before_names.get(member.name)
            if prior is None:
                changes.append(
                    f"Party + {member.name} (Lvl {member.level} "
                    f"{member.character_class})"
                )
            elif prior != member:
                changes.append(
                    f"Party ~ {member.name}: Lvl {prior.level} "
                    f"{prior.character_class} -> Lvl {member.level} "
                    f"{member.character_class}"
                )

    for npc_id, npc in after.npcs.items():
        prior = before.npcs.get(npc_id)
        if prior is None:
            changes.append(
                f"NPC + {npc.name} ({npc_id}): {npc.role}, {npc.status.value}, "
                f"{npc.attitude.value}"
            )
        elif prior != npc:
            deltas: list[str] = []
            if prior.status != npc.status:
                deltas.append(f"status {prior.status.value}->{npc.status.value}")
            if prior.attitude != npc.attitude:
                deltas.append(
                    f"attitude {prior.attitude.value}->{npc.attitude.value}"
                )
            if prior.location_id != npc.location_id:
                deltas.append(f"location {prior.location_id}->{npc.location_id}")
            if len(npc.notes) > len(prior.notes):
                deltas.append(f"+{len(npc.notes) - len(prior.notes)} note(s)")
            detail = ", ".join(deltas) if deltas else "fields updated"
            changes.append(f"NPC ~ {npc.name} ({npc_id}): {detail}")

    for faction_id, faction in after.factions.items():
        prior = before.factions.get(faction_id)
        if prior is None:
            changes.append(
                f"Faction + {faction.name} ({faction_id}) clock "
                f"{faction.clock_progress}/{faction.clock_max}"
            )
        elif prior != faction:
            deltas = []
            if (prior.clock_progress, prior.clock_max) != (
                faction.clock_progress,
                faction.clock_max,
            ):
                deltas.append(
                    f"clock {prior.clock_progress}/{prior.clock_max}->"
                    f"{faction.clock_progress}/{faction.clock_max}"
                )
            if prior.disposition_to_party != faction.disposition_to_party:
                deltas.append(
                    f"disposition {prior.disposition_to_party.value}->"
                    f"{faction.disposition_to_party.value}"
                )
            if prior.goal != faction.goal:
                deltas.append("goal updated")
            detail = ", ".join(deltas) if deltas else "fields updated"
            changes.append(f"Faction ~ {faction.name} ({faction_id}): {detail}")

    for loc_id, loc in after.locations.items():
        prior = before.locations.get(loc_id)
        if prior is None:
            changes.append(
                f"Location + {loc.name} ({loc_id}, {loc.location_type})"
            )
        elif prior != loc:
            changes.append(f"Location ~ {loc.name} ({loc_id}) updated")

    for quest_id, quest in after.quests.items():
        prior = before.quests.get(quest_id)
        if prior is None:
            changes.append(
                f"Quest + {quest.title} ({quest_id}) [{quest.status.value}]"
            )
        elif prior != quest:
            deltas = []
            if prior.status != quest.status:
                deltas.append(f"status {prior.status.value}->{quest.status.value}")
            if len(quest.completed_milestones) > len(prior.completed_milestones):
                deltas.append(
                    f"+{len(quest.completed_milestones) - len(prior.completed_milestones)} "
                    "milestone(s) completed"
                )
            if len(quest.clues_discovered) > len(prior.clues_discovered):
                deltas.append(
                    f"+{len(quest.clues_discovered) - len(prior.clues_discovered)} "
                    "clue(s) discovered"
                )
            detail = ", ".join(deltas) if deltas else "fields updated"
            changes.append(f"Quest ~ {quest.title} ({quest_id}): {detail}")

    if len(after.timeline) > len(before.timeline):
        for event in after.timeline[len(before.timeline) :]:
            changes.append(f"Timeline + [S{event.session_number}] {event.title}")

    added_clues = [
        clue
        for clue in after.secrets_and_clues_pool
        if clue not in before.secrets_and_clues_pool
    ]
    removed_clues = [
        clue
        for clue in before.secrets_and_clues_pool
        if clue not in after.secrets_and_clues_pool
    ]
    for clue in added_clues:
        changes.append(f"Clue Pool + {clue}")
    for clue in removed_clues:
        changes.append(f"Clue Pool - {clue}")

    if len(after.sessions) > len(before.sessions):
        for rec in after.sessions[len(before.sessions) :]:
            changes.append(f"Session + Session {rec.session_number}: {rec.title}")

    return campaign_models.StateDiffSummary(changes=changes)


def audit_continuity(
    state: campaign_models.CampaignState,
) -> campaign_models.ContinuityReport:
    """Audits a CampaignState for broken references and continuity conflicts."""
    issues: list[campaign_models.ContinuityIssue] = []

    if not state.party:
        issues.append(
            campaign_models.ContinuityIssue(
                severity="warning",
                category="party_missing",
                message=(
                    "No party members are registered; encounter CR balancing "
                    "requires at least one PC level."
                ),
            )
        )

    if (
        state.current_location_id
        and state.current_location_id not in state.locations
    ):
        issues.append(
            campaign_models.ContinuityIssue(
                severity="error",
                category="broken_reference",
                message=(
                    f"current_location_id {state.current_location_id!r} does "
                    "not exist in locations."
                ),
            )
        )

    for npc in state.npcs.values():
        if npc.location_id and npc.location_id not in state.locations:
            issues.append(
                campaign_models.ContinuityIssue(
                    severity="error",
                    category="broken_reference",
                    message=(
                        f"NPC {npc.name!r} ({npc.npc_id}) references missing "
                        f"location_id {npc.location_id!r}."
                    ),
                )
            )
        if npc.faction_id and npc.faction_id not in state.factions:
            issues.append(
                campaign_models.ContinuityIssue(
                    severity="error",
                    category="broken_reference",
                    message=(
                        f"NPC {npc.name!r} ({npc.npc_id}) references missing "
                        f"faction_id {npc.faction_id!r}."
                    ),
                )
            )

    for faction in state.factions.values():
        if faction.leader_npc_id:
            leader = state.npcs.get(faction.leader_npc_id)
            if leader is None:
                issues.append(
                    campaign_models.ContinuityIssue(
                        severity="error",
                        category="broken_reference",
                        message=(
                            f"Faction {faction.name!r} references missing "
                            f"leader_npc_id {faction.leader_npc_id!r}."
                        ),
                    )
                )
            elif leader.status == campaign_models.NpcStatus.DEAD:
                issues.append(
                    campaign_models.ContinuityIssue(
                        severity="warning",
                        category="npc_status_conflict",
                        message=(
                            f"Faction {faction.name!r} still lists dead NPC "
                            f"{leader.name!r} ({leader.npc_id}) as leader; "
                            "resolve succession in the next session."
                        ),
                    )
                )
        if faction.clock_name and faction.clock_progress >= faction.clock_max:
            issues.append(
                campaign_models.ContinuityIssue(
                    severity="warning",
                    category="clock_ready",
                    message=(
                        f"Faction {faction.name!r} completed clock "
                        f"{faction.clock_name!r} "
                        f"({faction.clock_progress}/{faction.clock_max}); "
                        "trigger its world-shaking consequence."
                    ),
                )
            )

    for quest in state.quests.values():
        if quest.patron_npc_id:
            patron = state.npcs.get(quest.patron_npc_id)
            if patron is None:
                issues.append(
                    campaign_models.ContinuityIssue(
                        severity="error",
                        category="broken_reference",
                        message=(
                            f"Quest {quest.title!r} references missing "
                            f"patron_npc_id {quest.patron_npc_id!r}."
                        ),
                    )
                )
            elif (
                quest.status == campaign_models.QuestStatus.ACTIVE
                and patron.status == campaign_models.NpcStatus.DEAD
            ):
                issues.append(
                    campaign_models.ContinuityIssue(
                        severity="warning",
                        category="npc_status_conflict",
                        message=(
                            f"Active quest {quest.title!r} has dead patron "
                            f"{patron.name!r}; update quest stakes or handoff."
                        ),
                    )
                )
        if quest.location_id and quest.location_id not in state.locations:
            issues.append(
                campaign_models.ContinuityIssue(
                    severity="error",
                    category="broken_reference",
                    message=(
                        f"Quest {quest.title!r} references missing "
                        f"location_id {quest.location_id!r}."
                    ),
                )
            )
        if quest.faction_id and quest.faction_id not in state.factions:
            issues.append(
                campaign_models.ContinuityIssue(
                    severity="error",
                    category="broken_reference",
                    message=(
                        f"Quest {quest.title!r} references missing "
                        f"faction_id {quest.faction_id!r}."
                    ),
                )
            )

    return campaign_models.ContinuityReport(
        campaign_id=state.campaign_id,
        issues=issues,
    )


def render_campaign_brief(
    state: campaign_models.CampaignState,
    *,
    max_recent_sessions: int = 3,
    max_brief_chars: int = 8000,
) -> str:
    """Builds a bounded Campaign Bible snapshot with sliding-window compaction.

    Older sessions beyond ``max_recent_sessions`` are compacted into an
    "Earlier Campaign Arcs Summary" section, and overall prompt size is capped
    at ``max_brief_chars`` so agents fetch deep history via
    ``semantic_search_memory`` or ``get_entity_dossier``.
    """
    lines: list[str] = [
        f"# Campaign Brief: {state.title}",
        f"- **Campaign ID:** `{state.campaign_id}`",
        f"- **Ruleset:** {state.ruleset}",
        f'- **Setting:** {state.setting_name or "(unset)"}',
        f"- **Tone:** {state.tone}",
        f"- **In-World Date:** {state.current_in_world_date}",
        f"- **Last Played Session:** {state.current_session_number}",
        f"- **Next Session:** {state.next_session_number()}",
    ]
    if state.current_location_id:
        loc = state.locations.get(state.current_location_id)
        if loc is not None:
            loc_label = f"{loc.name} (`{loc.location_id}`)"
        else:
            loc_label = f"`{state.current_location_id}`"
        lines.append(f"- **Party Location:** {loc_label}")
    if state.premise:
        lines.append(f"- **Premise:** {state.premise}")
    if state.central_tension:
        lines.append(f"- **Central Tension:** {state.central_tension}")

    lines.append("")
    lines.append("## Party & 5e Encounter Budget")
    if state.party:
        levels = state.party_levels()
        thresholds = dnd5e_rules.calculate_party_thresholds(levels)
        for member in state.party:
            extra = f" — {member.notes}" if member.notes else ""
            lines.append(
                f"- **{member.name}**: Level {member.level} {member.species} "
                f"{member.character_class}{extra}"
            )
        lines.append(
            f'- **Encounter XP Thresholds**: Easy {thresholds["easy"]} | '
            f'Medium {thresholds["medium"]} | Hard {thresholds["hard"]} | '
            f'Deadly {thresholds["deadly"]} | Daily Budget '
            f'{thresholds["daily_budget"]} XP'
        )
    else:
        lines.append("- (No party members defined yet.)")

    lines.append("")
    lines.append("## Active & Rumored Quests")
    open_quests = [
        quest
        for quest in state.quests.values()
        if quest.status
        in (
            campaign_models.QuestStatus.ACTIVE,
            campaign_models.QuestStatus.RUMORED,
        )
    ]
    if open_quests:
        for quest in open_quests:
            lines.append(
                f"- **[{quest.status.value.upper()}] {quest.title}** "
                f"(`{quest.quest_id}`): {quest.summary}"
            )
            if quest.stakes:
                lines.append(f"  - Stakes: {quest.stakes}")
            remaining = [
                beat
                for beat in quest.milestones
                if beat not in quest.completed_milestones
            ]
            if remaining:
                lines.append(f'  - Next milestones: {"; ".join(remaining)}')
    else:
        lines.append("- (No open quests yet.)")

    lines.append("")
    lines.append("## Factions & Progress Clocks")
    if state.factions:
        for faction in state.factions.values():
            clock_text = ""
            if faction.clock_name:
                clock_bar = _format_clock(faction.clock_progress, faction.clock_max)
                clock_text = f' | Clock "{faction.clock_name}": {clock_bar}'
            lines.append(
                f"- **{faction.name}** (`{faction.faction_id}`, "
                f"{faction.disposition_to_party.value}){clock_text}"
            )
            if faction.goal:
                lines.append(f"  - Goal: {faction.goal}")
    else:
        lines.append("- (No factions recorded yet.)")

    lines.append("")
    lines.append("## Key NPCs")
    if state.npcs:
        for npc in state.npcs.values():
            loc_tag = f" @ `{npc.location_id}`" if npc.location_id else ""
            fac_tag = f" [{npc.faction_id}]" if npc.faction_id else ""
            lines.append(
                f"- **{npc.name}** (`{npc.npc_id}`): {npc.role} | "
                f"{npc.status.value}, {npc.attitude.value}{loc_tag}{fac_tag}"
            )
            if npc.motivation:
                lines.append(f"  - Motivation: {npc.motivation}")
            if npc.secret:
                lines.append(f"  - Secret: {npc.secret}")
    else:
        lines.append("- (No NPCs recorded yet.)")

    lines.append("")
    lines.append("## Known Locations")
    if state.locations:
        for loc in state.locations.values():
            lines.append(
                f"- **{loc.name}** (`{loc.location_id}`, {loc.location_type}): "
                f"{loc.description}"
            )
    else:
        lines.append("- (No locations recorded yet.)")

    if state.secrets_and_clues_pool:
        lines.append("")
        lines.append("## Unrevealed Secrets & Clues Pool")
        for clue in state.secrets_and_clues_pool:
            lines.append(f"- {clue}")

    if state.sessions:
        if len(state.sessions) > max_recent_sessions:
            older = state.sessions[:-max_recent_sessions]
            titles = ", ".join(
                f"S{rec.session_number}: {rec.title}" for rec in older
            )
            lines.append("")
            lines.append("## Earlier Campaign Arcs Summary")
            lines.append(
                f"- Compacted {len(older)} earlier session(s) ({titles}). "
                "Use `semantic_search_memory` to retrieve full details."
            )
        lines.append("")
        lines.append("## Recent Sessions")
        for record in state.sessions[-max_recent_sessions:]:
            lines.append(
                f"- **Session {record.session_number}: {record.title}** "
                f'({record.in_world_date or "date unset"})'
            )
            if record.player_recap:
                lines.append(f"  - Recap: {record.player_recap}")
            if record.hooks_for_next_session:
                lines.append(
                    f'  - Open Hooks: {"; ".join(record.hooks_for_next_session)}'
                )

    report = audit_continuity(state)
    if report.issues:
        lines.append("")
        lines.append("## Continuity Alerts")
        for issue in report.issues:
            lines.append(
                f"- [{issue.severity.upper()} / {issue.category}] {issue.message}"
            )

    rendered = "\n".join(lines) + "\n"
    if max_brief_chars > 0 and len(rendered) > max_brief_chars:
        notice = (
            "\n... [Campaign brief compacted to fit context budget; call "
            "`semantic_search_memory` or `get_entity_dossier` for full lore.]\n"
        )
        cutoff = max(0, max_brief_chars - len(notice))
        return rendered[:cutoff].rstrip() + notice
    return rendered


class CampaignStore:
    """File-backed Campaign Bible repository and Markdown vault exporter."""

    def __init__(self, campaign_dir: pathlib.Path | str):
        """Initializes the store rooted at campaign_dir."""
        self.campaign_dir = pathlib.Path(campaign_dir)
        self._thread_lock = threading.RLock()

    @property
    def state_path(self) -> pathlib.Path:
        """Path to the canonical campaign.json file."""
        return self.campaign_dir / CAMPAIGN_JSON_FILENAME

    @property
    def bible_dir(self) -> pathlib.Path:
        """Directory where Markdown Campaign Bible files are exported."""
        return self.campaign_dir / BIBLE_DIRNAME

    @property
    def sessions_dir(self) -> pathlib.Path:
        """Directory where session prep and recap Markdown files are stored."""
        return self.campaign_dir / SESSIONS_DIRNAME

    @property
    def history_dir(self) -> pathlib.Path:
        """Directory storing pre-mutation CampaignState snapshots."""
        return self.campaign_dir / HISTORY_DIRNAME

    @property
    def traces_dir(self) -> pathlib.Path:
        """Directory storing per-workflow JSONL execution traces."""
        return self.campaign_dir / TRACES_DIRNAME

    @contextlib.contextmanager
    def _exclusive_lock(self) -> Iterator[None]:
        """Serializes read-modify-write mutations across threads and processes."""
        with self._thread_lock:
            self.campaign_dir.mkdir(parents=True, exist_ok=True)
            if fcntl is None:  # pragma: no cover - Windows fallback
                yield
                return
            lock_path = self.campaign_dir / _LOCK_FILENAME
            with open(lock_path, "a+", encoding="utf-8") as lock_file:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def exists(self) -> bool:
        """Returns whether campaign.json exists on disk."""
        return self.state_path.is_file()

    def clone_to_staging(self, staging_dir: pathlib.Path | str) -> CampaignStore:
        """Creates an isolated staging CampaignStore copy for dry-run previews."""
        staged_store = CampaignStore(staging_dir)
        staged_store.save(self.load(), export_bible=False)
        return staged_store

    def create_snapshot(
        self,
        *,
        label: str = "snapshot",
        max_snapshots: int = _DEFAULT_MAX_SNAPSHOTS,
    ) -> pathlib.Path | None:
        """Saves a timestamped backup of campaign.json under history/."""
        if not self.exists():
            return None
        safe_label = campaign_models.slugify_id(label)
        stamp = datetime.datetime.now(datetime.UTC).strftime(
            "%Y%m%dT%H%M%S_%fZ"
        )
        snapshot_path = self.history_dir / f"campaign_{stamp}_{safe_label}.json"
        _write_text_atomic(snapshot_path, self.state_path.read_text("utf-8"))
        logger.info("Saved Campaign Bible snapshot to %s", snapshot_path)

        existing = sorted(self.history_dir.glob("campaign_*.json"))
        excess = len(existing) - max(1, max_snapshots)
        for stale_path in existing[: max(0, excess)]:
            stale_path.unlink(missing_ok=True)
        return snapshot_path

    def list_snapshots(self) -> Sequence[pathlib.Path]:
        """Returns saved history snapshots ordered oldest to newest."""
        if not self.history_dir.is_dir():
            return ()
        return tuple(sorted(self.history_dir.glob("campaign_*.json")))

    def rollback_to_snapshot(
        self, snapshot_path: pathlib.Path | str
    ) -> campaign_models.CampaignState:
        """Restores campaign.json from a saved snapshot and re-exports the Bible."""
        target = pathlib.Path(snapshot_path)
        restored = campaign_models.CampaignState.model_validate_json(
            target.read_text(encoding="utf-8")
        )
        with self._exclusive_lock():
            self.create_snapshot(label="pre_rollback")
            self._save_unlocked(restored, export_bible=True)
        logger.info("Rolled back Campaign Bible from %s", target)
        return restored

    def create_campaign(
        self,
        *,
        title: str,
        setting_name: str = "",
        premise: str = "",
        tone: str = "heroic fantasy",
        central_tension: str = "",
        party: Sequence[campaign_models.PartyMember] | None = None,
        party_size: int = 4,
        party_level: int = 3,
        overwrite: bool = False,
    ) -> campaign_models.CampaignState:
        """Creates and persists a fresh CampaignState and exports its Bible."""
        with self._exclusive_lock():
            if self.exists() and not overwrite:
                raise FileExistsError(
                    f"Campaign already exists at {self.state_path}. "
                    "Pass overwrite=True to replace it."
                )

            if party is not None:
                roster = list(party)
            else:
                default_classes = (
                    "Fighter",
                    "Cleric",
                    "Rogue",
                    "Wizard",
                    "Ranger",
                    "Bard",
                    "Paladin",
                    "Warlock",
                )
                roster = [
                    campaign_models.PartyMember(
                        name=f"PC {index + 1}",
                        character_class=default_classes[
                            index % len(default_classes)
                        ],
                        level=party_level,
                    )
                    for index in range(max(1, party_size))
                ]

            state = campaign_models.CampaignState(
                campaign_id=campaign_models.slugify_id(title),
                title=title.strip(),
                setting_name=setting_name.strip(),
                premise=premise.strip(),
                tone=tone.strip() or "heroic fantasy",
                central_tension=central_tension.strip(),
                party=roster,
            )
            self._save_unlocked(state, export_bible=True)
            return state

    def load(self) -> campaign_models.CampaignState:
        """Loads and validates CampaignState from campaign.json."""
        raw_json = self.state_path.read_text(encoding="utf-8")
        return campaign_models.CampaignState.model_validate_json(raw_json)

    def _save_unlocked(
        self,
        state: campaign_models.CampaignState,
        *,
        export_bible: bool = True,
    ) -> None:
        """Writes campaign.json without acquiring the lock."""
        serialized = state.model_dump_json(indent=2) + "\n"
        _write_text_atomic(self.state_path, serialized)
        if export_bible:
            self.export_markdown_bible(state)

    def save(
        self,
        state: campaign_models.CampaignState,
        *,
        export_bible: bool = True,
    ) -> None:
        """Atomically persists CampaignState and optionally exports Markdown docs."""
        with self._exclusive_lock():
            self._save_unlocked(state, export_bible=export_bible)

    def upsert_party_member(
        self,
        *,
        name: str,
        character_class: str = "",
        level: int | None = None,
        species: str = "",
        background: str = "",
        notes: str = "",
    ) -> campaign_models.PartyMember:
        """Adds or updates a player character in the campaign party roster."""
        with self._exclusive_lock():
            state = self.load()
            clean_name = name.strip()
            match_index = next(
                (
                    index
                    for index, member in enumerate(state.party)
                    if member.name.lower() == clean_name.lower()
                ),
                None,
            )
            if match_index is None:
                member = campaign_models.PartyMember(
                    name=clean_name,
                    character_class=character_class.strip() or "Adventurer",
                    level=level if level is not None else 1,
                    species=species.strip() or "Human",
                    background=background.strip(),
                    notes=notes.strip(),
                )
                state.party.append(member)
            else:
                existing = state.party[match_index]
                member = existing.model_copy(
                    update={
                        "name": clean_name,
                        "character_class": (
                            character_class.strip() or existing.character_class
                        ),
                        "level": level if level is not None else existing.level,
                        "species": species.strip() or existing.species,
                        "background": background.strip() or existing.background,
                        "notes": notes.strip() or existing.notes,
                    }
                )
                state.party[match_index] = member
            self._save_unlocked(state)
            return member

    def upsert_npc(
        self,
        *,
        name: str,
        npc_id: str = "",
        role: str = "",
        location_id: str = "",
        faction_id: str = "",
        status: str = "",
        attitude: str = "",
        personality: str = "",
        motivation: str = "",
        secret: str = "",
        voice_cue: str = "",
        stat_block_ref: str = "",
        note: str = "",
        last_seen_session: int | None = None,
    ) -> campaign_models.Npc:
        """Creates or updates an NPC in the Campaign Bible, preserving prior notes."""
        with self._exclusive_lock():
            state = self.load()
            resolved_id = campaign_models.slugify_id(npc_id or name)
            existing = state.npcs.get(resolved_id)

            if existing is None:
                npc = campaign_models.Npc(
                    npc_id=resolved_id,
                    name=name.strip(),
                    role=role.strip(),
                    location_id=location_id.strip(),
                    faction_id=faction_id.strip(),
                    status=(
                        campaign_models.NpcStatus(status.strip().lower())
                        if status.strip()
                        else campaign_models.NpcStatus.ALIVE
                    ),
                    attitude=(
                        campaign_models.NpcAttitude(attitude.strip().lower())
                        if attitude.strip()
                        else campaign_models.NpcAttitude.NEUTRAL
                    ),
                    personality=personality.strip(),
                    motivation=motivation.strip(),
                    secret=secret.strip(),
                    voice_cue=voice_cue.strip(),
                    stat_block_ref=stat_block_ref.strip() or "commoner",
                    last_seen_session=(
                        last_seen_session or state.current_session_number
                    ),
                    notes=[note.strip()] if note.strip() else [],
                )
            else:
                npc = existing.model_copy(
                    update={
                        "name": name.strip() or existing.name,
                        "role": role.strip() or existing.role,
                        "location_id": location_id.strip() or existing.location_id,
                        "faction_id": faction_id.strip() or existing.faction_id,
                        "status": (
                            campaign_models.NpcStatus(status.strip().lower())
                            if status.strip()
                            else existing.status
                        ),
                        "attitude": (
                            campaign_models.NpcAttitude(attitude.strip().lower())
                            if attitude.strip()
                            else existing.attitude
                        ),
                        "personality": personality.strip() or existing.personality,
                        "motivation": motivation.strip() or existing.motivation,
                        "secret": secret.strip() or existing.secret,
                        "voice_cue": voice_cue.strip() or existing.voice_cue,
                        "stat_block_ref": (
                            stat_block_ref.strip() or existing.stat_block_ref
                        ),
                        "last_seen_session": (
                            last_seen_session
                            if last_seen_session is not None
                            else existing.last_seen_session
                        ),
                        "notes": _merge_unique(
                            existing.notes,
                            [note] if note.strip() else [],
                        ),
                    }
                )

            state.npcs[resolved_id] = npc
            self._save_unlocked(state)
            return npc

    def upsert_faction(
        self,
        *,
        name: str,
        faction_id: str = "",
        summary: str = "",
        goal: str = "",
        leader_npc_id: str = "",
        clock_name: str = "",
        clock_progress: int | None = None,
        clock_max: int | None = None,
        disposition_to_party: str = "",
        resources: Sequence[str] = (),
        allies: Sequence[str] = (),
        rivals: Sequence[str] = (),
    ) -> campaign_models.Faction:
        """Creates or updates a Faction in the Campaign Bible."""
        with self._exclusive_lock():
            state = self.load()
            resolved_id = campaign_models.slugify_id(faction_id or name)
            existing = state.factions.get(resolved_id)

            if existing is None:
                max_segments = clock_max if clock_max is not None else 6
                progress = clock_progress if clock_progress is not None else 0
                disposition = campaign_models.NpcAttitude.NEUTRAL
                if disposition_to_party.strip():
                    disposition = campaign_models.NpcAttitude(
                        disposition_to_party.strip().lower()
                    )
                faction = campaign_models.Faction(
                    faction_id=resolved_id,
                    name=name.strip(),
                    summary=summary.strip(),
                    goal=goal.strip(),
                    leader_npc_id=leader_npc_id.strip(),
                    clock_name=clock_name.strip(),
                    clock_progress=max(0, min(progress, max_segments)),
                    clock_max=max(1, max_segments),
                    disposition_to_party=disposition,
                    resources=_merge_unique((), resources),
                    allies=_merge_unique((), allies),
                    rivals=_merge_unique((), rivals),
                )
            else:
                max_segments = (
                    max(1, clock_max)
                    if clock_max is not None
                    else existing.clock_max
                )
                raw_progress = (
                    clock_progress
                    if clock_progress is not None
                    else existing.clock_progress
                )
                disposition = existing.disposition_to_party
                if disposition_to_party.strip():
                    disposition = campaign_models.NpcAttitude(
                        disposition_to_party.strip().lower()
                    )
                faction = existing.model_copy(
                    update={
                        "name": name.strip() or existing.name,
                        "summary": summary.strip() or existing.summary,
                        "goal": goal.strip() or existing.goal,
                        "leader_npc_id": (
                            leader_npc_id.strip() or existing.leader_npc_id
                        ),
                        "clock_name": clock_name.strip() or existing.clock_name,
                        "clock_progress": max(0, min(raw_progress, max_segments)),
                        "clock_max": max_segments,
                        "disposition_to_party": disposition,
                        "resources": _merge_unique(existing.resources, resources),
                        "allies": _merge_unique(existing.allies, allies),
                        "rivals": _merge_unique(existing.rivals, rivals),
                    }
                )

            state.factions[resolved_id] = faction
            self._save_unlocked(state)
            return faction

    def tick_faction_clock(
        self,
        *,
        faction_id: str,
        delta: int,
        reason: str = "",
    ) -> tuple[campaign_models.Faction, bool]:
        """Advances or rolls back a faction's progress clock and logs a world event."""
        with self._exclusive_lock():
            state = self.load()
            resolved_id = campaign_models.slugify_id(faction_id)
            if resolved_id not in state.factions:
                raise KeyError(
                    f"Faction {faction_id!r} not found in Campaign Bible."
                )

            faction = state.factions[resolved_id]
            new_progress = max(
                0, min(faction.clock_progress + delta, faction.clock_max)
            )
            updated = faction.model_copy(update={"clock_progress": new_progress})
            state.factions[resolved_id] = updated

            if reason.strip():
                state.timeline.append(
                    campaign_models.WorldEvent(
                        session_number=state.current_session_number,
                        title=f"Faction Clock Shift: {updated.name}",
                        summary=(
                            f'{reason.strip()} (Clock "{updated.clock_name}": '
                            f"{faction.clock_progress} -> {updated.clock_progress}/"
                            f"{updated.clock_max})"
                        ),
                        in_world_date=state.current_in_world_date,
                        involved_faction_ids=[resolved_id],
                    )
                )

            self._save_unlocked(state)
            return updated, updated.clock_progress >= updated.clock_max

    def upsert_location(
        self,
        *,
        name: str,
        location_id: str = "",
        region: str = "",
        location_type: str = "",
        description: str = "",
        atmosphere: str = "",
        notable_features: Sequence[str] = (),
        connected_location_ids: Sequence[str] = (),
        controlling_faction_id: str = "",
        known_to_party: bool | None = None,
        mark_visited_session: int | None = None,
        set_as_current: bool = False,
    ) -> campaign_models.Location:
        """Creates or updates a Location in the Campaign Bible."""
        with self._exclusive_lock():
            state = self.load()
            resolved_id = campaign_models.slugify_id(location_id or name)
            existing = state.locations.get(resolved_id)

            if existing is None:
                visited: list[int] = []
                if mark_visited_session is not None:
                    visited.append(mark_visited_session)
                location = campaign_models.Location(
                    location_id=resolved_id,
                    name=name.strip(),
                    region=region.strip(),
                    location_type=location_type.strip() or "settlement",
                    description=description.strip(),
                    atmosphere=atmosphere.strip(),
                    notable_features=_merge_unique((), notable_features),
                    connected_location_ids=_merge_unique(
                        (), connected_location_ids
                    ),
                    controlling_faction_id=controlling_faction_id.strip(),
                    known_to_party=(
                        True if known_to_party is None else known_to_party
                    ),
                    visited_sessions=visited,
                )
            else:
                visited = list(existing.visited_sessions)
                if (
                    mark_visited_session is not None
                    and mark_visited_session not in visited
                ):
                    visited.append(mark_visited_session)
                location = existing.model_copy(
                    update={
                        "name": name.strip() or existing.name,
                        "region": region.strip() or existing.region,
                        "location_type": (
                            location_type.strip() or existing.location_type
                        ),
                        "description": description.strip() or existing.description,
                        "atmosphere": atmosphere.strip() or existing.atmosphere,
                        "notable_features": _merge_unique(
                            existing.notable_features, notable_features
                        ),
                        "connected_location_ids": _merge_unique(
                            existing.connected_location_ids, connected_location_ids
                        ),
                        "controlling_faction_id": (
                            controlling_faction_id.strip()
                            or existing.controlling_faction_id
                        ),
                        "known_to_party": (
                            existing.known_to_party
                            if known_to_party is None
                            else known_to_party
                        ),
                        "visited_sessions": visited,
                    }
                )

            state.locations[resolved_id] = location
            if set_as_current:
                state.current_location_id = resolved_id
            self._save_unlocked(state)
            return location

    def upsert_quest(
        self,
        *,
        title: str,
        quest_id: str = "",
        summary: str = "",
        status: str = "",
        patron_npc_id: str = "",
        location_id: str = "",
        faction_id: str = "",
        stakes: str = "",
        milestones: Sequence[str] = (),
        completed_milestones: Sequence[str] = (),
        clues_discovered: Sequence[str] = (),
        reward_summary: str = "",
    ) -> campaign_models.Quest:
        """Creates or updates a Quest, merging milestones and discovered clues."""
        with self._exclusive_lock():
            state = self.load()
            resolved_id = campaign_models.slugify_id(quest_id or title)
            existing = state.quests.get(resolved_id)

            if existing is None:
                quest = campaign_models.Quest(
                    quest_id=resolved_id,
                    title=title.strip(),
                    summary=summary.strip(),
                    status=(
                        campaign_models.QuestStatus(status.strip().lower())
                        if status.strip()
                        else campaign_models.QuestStatus.ACTIVE
                    ),
                    patron_npc_id=patron_npc_id.strip(),
                    location_id=location_id.strip(),
                    faction_id=faction_id.strip(),
                    stakes=stakes.strip(),
                    milestones=_merge_unique((), milestones),
                    completed_milestones=_merge_unique((), completed_milestones),
                    clues_discovered=_merge_unique((), clues_discovered),
                    reward_summary=reward_summary.strip(),
                )
            else:
                quest = existing.model_copy(
                    update={
                        "title": title.strip() or existing.title,
                        "summary": summary.strip() or existing.summary,
                        "status": (
                            campaign_models.QuestStatus(status.strip().lower())
                            if status.strip()
                            else existing.status
                        ),
                        "patron_npc_id": (
                            patron_npc_id.strip() or existing.patron_npc_id
                        ),
                        "location_id": location_id.strip() or existing.location_id,
                        "faction_id": faction_id.strip() or existing.faction_id,
                        "stakes": stakes.strip() or existing.stakes,
                        "milestones": _merge_unique(existing.milestones, milestones),
                        "completed_milestones": _merge_unique(
                            existing.completed_milestones, completed_milestones
                        ),
                        "clues_discovered": _merge_unique(
                            existing.clues_discovered, clues_discovered
                        ),
                        "reward_summary": (
                            reward_summary.strip() or existing.reward_summary
                        ),
                    }
                )

            state.quests[resolved_id] = quest
            self._save_unlocked(state)
            return quest

    def record_world_event(
        self,
        *,
        title: str,
        summary: str,
        session_number: int | None = None,
        in_world_date: str = "",
        involved_npc_ids: Sequence[str] = (),
        involved_faction_ids: Sequence[str] = (),
        location_id: str = "",
    ) -> campaign_models.WorldEvent:
        """Appends a canonical event to the campaign timeline."""
        with self._exclusive_lock():
            state = self.load()
            event = campaign_models.WorldEvent(
                session_number=(
                    state.current_session_number
                    if session_number is None
                    else session_number
                ),
                title=title.strip(),
                summary=summary.strip(),
                in_world_date=(
                    in_world_date.strip() or state.current_in_world_date
                ),
                involved_npc_ids=_merge_unique((), involved_npc_ids),
                involved_faction_ids=_merge_unique((), involved_faction_ids),
                location_id=location_id.strip(),
            )
            state.timeline.append(event)
            self._save_unlocked(state)
            return event

    def add_secret_clue(self, clue: str) -> list[str]:
        """Adds an unrevealed secret or clue to the DM's clue pool."""
        with self._exclusive_lock():
            state = self.load()
            state.secrets_and_clues_pool = _merge_unique(
                state.secrets_and_clues_pool, [clue]
            )
            self._save_unlocked(state)
            return list(state.secrets_and_clues_pool)

    def consume_secret_clue(
        self, clue_substring: str
    ) -> tuple[str | None, list[str]]:
        """Removes the first clue matching clue_substring from the unrevealed pool."""
        needle = clue_substring.strip().lower()
        if not needle:
            return None, list(self.load().secrets_and_clues_pool)
        with self._exclusive_lock():
            state = self.load()
            removed: str | None = None
            remaining: list[str] = []
            for clue in state.secrets_and_clues_pool:
                if removed is None and needle in clue.lower():
                    removed = clue
                else:
                    remaining.append(clue)
            if removed is not None:
                state.secrets_and_clues_pool = remaining
                self._save_unlocked(state)
            return removed, list(state.secrets_and_clues_pool)

    def record_session_prep(
        self,
        *,
        session_number: int,
        title: str,
        markdown_content: str,
    ) -> pathlib.Path:
        """Writes a generated session prep module and links it in CampaignState."""
        filename = f"session_{session_number:03d}.md"
        relative_path = f"{SESSIONS_DIRNAME}/{filename}"
        target_path = self.sessions_dir / filename
        _write_text_atomic(target_path, markdown_content.rstrip() + "\n")

        with self._exclusive_lock():
            state = self.load()
            existing_index = next(
                (
                    index
                    for index, rec in enumerate(state.sessions)
                    if rec.session_number == session_number
                ),
                None,
            )
            if existing_index is None:
                state.sessions.append(
                    campaign_models.SessionRecord(
                        session_number=session_number,
                        title=title.strip() or f"Session {session_number}",
                        in_world_date=state.current_in_world_date,
                        prep_file=relative_path,
                    )
                )
                state.sessions.sort(key=lambda rec: rec.session_number)
            else:
                existing = state.sessions[existing_index]
                state.sessions[existing_index] = existing.model_copy(
                    update={
                        "title": title.strip() or existing.title,
                        "prep_file": relative_path,
                    }
                )

            self._save_unlocked(state)
        return target_path

    def record_session_recap(
        self,
        *,
        session_number: int,
        title: str,
        player_recap: str,
        dm_notes: str,
        markdown_content: str,
        xp_awarded_per_pc: int = 0,
        loot_awarded: Sequence[str] = (),
        hooks_for_next_session: Sequence[str] = (),
        in_world_date: str = "",
    ) -> pathlib.Path:
        """Persists a post-session recap, advances session counter, and exports."""
        filename = f"session_{session_number:03d}_recap.md"
        relative_path = f"{SESSIONS_DIRNAME}/{filename}"
        target_path = self.sessions_dir / filename
        _write_text_atomic(target_path, markdown_content.rstrip() + "\n")

        with self._exclusive_lock():
            state = self.load()
            effective_date = in_world_date.strip() or state.current_in_world_date
            state.current_in_world_date = effective_date
            state.current_session_number = max(
                state.current_session_number, session_number
            )
            state.party_inventory_highlights = _merge_unique(
                state.party_inventory_highlights, loot_awarded
            )

            existing_index = next(
                (
                    index
                    for index, rec in enumerate(state.sessions)
                    if rec.session_number == session_number
                ),
                None,
            )
            if existing_index is None:
                state.sessions.append(
                    campaign_models.SessionRecord(
                        session_number=session_number,
                        title=title.strip() or f"Session {session_number}",
                        in_world_date=effective_date,
                        recap_file=relative_path,
                        player_recap=player_recap.strip(),
                        dm_notes=dm_notes.strip(),
                        xp_awarded_per_pc=max(0, xp_awarded_per_pc),
                        loot_awarded=_merge_unique((), loot_awarded),
                        hooks_for_next_session=_merge_unique(
                            (), hooks_for_next_session
                        ),
                    )
                )
                state.sessions.sort(key=lambda rec: rec.session_number)
            else:
                existing = state.sessions[existing_index]
                state.sessions[existing_index] = existing.model_copy(
                    update={
                        "title": title.strip() or existing.title,
                        "in_world_date": effective_date,
                        "recap_file": relative_path,
                        "player_recap": (
                            player_recap.strip() or existing.player_recap
                        ),
                        "dm_notes": dm_notes.strip() or existing.dm_notes,
                        "xp_awarded_per_pc": max(
                            existing.xp_awarded_per_pc, xp_awarded_per_pc
                        ),
                        "loot_awarded": _merge_unique(
                            existing.loot_awarded, loot_awarded
                        ),
                        "hooks_for_next_session": _merge_unique(
                            existing.hooks_for_next_session, hooks_for_next_session
                        ),
                    }
                )

            self._save_unlocked(state)
        return target_path

    def search_lore(self, query: str) -> Sequence[str]:
        """Performs tokenized multi-word search across all Campaign Bible entities."""
        tokens = [tok for tok in query.strip().lower().split() if tok]
        if not tokens:
            return ()
        state = self.load()
        scored_hits: list[tuple[int, str]] = []

        def _score(blob: str) -> int:
            lower_blob = blob.lower()
            if not all(token in lower_blob for token in tokens):
                return 0
            return sum(lower_blob.count(token) for token in tokens)

        for npc in state.npcs.values():
            blob = " ".join(
                (
                    npc.npc_id,
                    npc.name,
                    npc.role,
                    npc.location_id,
                    npc.faction_id,
                    npc.personality,
                    npc.motivation,
                    npc.secret,
                    " ".join(npc.notes),
                )
            )
            score = _score(blob)
            if score:
                scored_hits.append(
                    (
                        score,
                        (f"[NPC:{npc.npc_id}] {npc.name} ({npc.role}, "
                        f"{npc.status.value}, {npc.attitude.value})"),
                    )
                )

        for faction in state.factions.values():
            blob = " ".join(
                (
                    faction.faction_id,
                    faction.name,
                    faction.summary,
                    faction.goal,
                    faction.clock_name,
                    " ".join(faction.resources),
                )
            )
            score = _score(blob)
            if score:
                scored_hits.append(
                    (
                        score,
                        (f"[Faction:{faction.faction_id}] {faction.name} — "
                        f"{faction.goal}"),
                    )
                )

        for loc in state.locations.values():
            blob = " ".join(
                (
                    loc.location_id,
                    loc.name,
                    loc.region,
                    loc.description,
                    loc.atmosphere,
                    " ".join(loc.notable_features),
                )
            )
            score = _score(blob)
            if score:
                scored_hits.append(
                    (
                        score,
                        (f"[Location:{loc.location_id}] {loc.name} "
                        f"({loc.location_type})"),
                    )
                )

        for quest in state.quests.values():
            blob = " ".join(
                (
                    quest.quest_id,
                    quest.title,
                    quest.summary,
                    quest.stakes,
                    " ".join(quest.milestones),
                    " ".join(quest.clues_discovered),
                )
            )
            score = _score(blob)
            if score:
                scored_hits.append(
                    (
                        score,
                        (f"[Quest:{quest.quest_id}] {quest.title} "
                        f"[{quest.status.value}]"),
                    )
                )

        for event in state.timeline:
            blob = f"{event.title} {event.summary}"
            score = _score(blob)
            if score:
                scored_hits.append(
                    (
                        score,
                        (f"[Event:S{event.session_number}] {event.title}: "
                        f"{event.summary}"),
                    )
                )

        for clue in state.secrets_and_clues_pool:
            score = _score(clue)
            if score:
                scored_hits.append((score, f"[Clue] {clue}"))

        for rec in state.sessions:
            blob = (
                f"{rec.title} {rec.player_recap} {rec.dm_notes} "
                f'{" ".join(rec.hooks_for_next_session)}'
            )
            score = _score(blob)
            if score:
                scored_hits.append(
                    (score, f"[Session {rec.session_number}] {rec.title}")
                )

        scored_hits.sort(key=lambda item: item[0], reverse=True)
        return tuple(label for _, label in scored_hits)

    def export_markdown_bible(
        self,
        state: campaign_models.CampaignState | None = None,
    ) -> Sequence[pathlib.Path]:
        """Exports an Obsidian-friendly Markdown Campaign Bible under bible/."""
        campaign = state if state is not None else self.load()
        written: list[pathlib.Path] = []

        files = (
            ("INDEX.md", self._render_index_md(campaign)),
            ("party.md", self._render_party_md(campaign)),
            ("factions.md", self._render_factions_md(campaign)),
            ("npcs.md", self._render_npcs_md(campaign)),
            ("locations.md", self._render_locations_md(campaign)),
            ("quests.md", self._render_quests_md(campaign)),
            ("timeline.md", self._render_timeline_md(campaign)),
        )
        for filename, content in files:
            out_path = self.bible_dir / filename
            _write_text_atomic(out_path, content)
            written.append(out_path)
        return tuple(written)

    def _render_index_md(self, state: campaign_models.CampaignState) -> str:
        report = audit_continuity(state)
        lines = [
            f"# {state.title} — Campaign Bible",
            "",
            f"- **Schema Version:** {state.schema_version}",
            f"- **Ruleset:** `{state.ruleset}`",
            f'- **Setting:** {state.setting_name or "TBD"}',
            f"- **Tone:** {state.tone}",
            f"- **Current In-World Date:** {state.current_in_world_date}",
            f"- **Sessions Played:** {state.current_session_number}",
            f"- **Next Session Number:** {state.next_session_number()}",
            "",
            "## Premise",
            state.premise or "_No premise set yet._",
            "",
            "## Central Tension",
            state.central_tension or "_No central tension defined yet._",
            "",
            "## Vault Navigation",
            "- [Party & Encounter Budgets](party.md)",
            "- [Factions & Clocks](factions.md)",
            "- [NPC Roster](npcs.md)",
            "- [Locations](locations.md)",
            "- [Quests & Threads](quests.md)",
            "- [Timeline & Clues](timeline.md)",
            "",
            "## Continuity Status",
        ]
        if not report.issues:
            lines.append("- All Campaign Bible references and clocks are healthy.")
        else:
            for issue in report.issues:
                lines.append(
                    f"- **{issue.severity.upper()}** (`{issue.category}`): "
                    f"{issue.message}"
                )
        if state.sessions:
            lines.extend(["", "## Session Archive"])
            for rec in state.sessions:
                links: list[str] = []
                if rec.prep_file:
                    links.append(f"[Prep](../{rec.prep_file})")
                if rec.recap_file:
                    links.append(f"[Recap](../{rec.recap_file})")
                link_str = f' — {" | ".join(links)}' if links else ""
                lines.append(
                    f"- **Session {rec.session_number}: {rec.title}**{link_str}"
                )
        return "\n".join(lines) + "\n"

    def _render_party_md(self, state: campaign_models.CampaignState) -> str:
        lines = [f"# Party — {state.title}", ""]
        if state.party:
            lines.extend(
                [
                    "| Name | Species | Class | Level | Background | Notes |",
                    "| :--- | :--- | :--- | ---: | :--- | :--- |",
                ]
            )
            for member in state.party:
                lines.append(
                    f"| {member.name} | {member.species} | "
                    f"{member.character_class} | {member.level} | "
                    f'{member.background or "-"} | {member.notes or "-"} |'
                )
            thresholds = dnd5e_rules.calculate_party_thresholds(
                state.party_levels()
            )
            lines.extend(
                [
                    "",
                    "## 5e Encounter XP Thresholds",
                    f'- **Easy:** {thresholds["easy"]} XP',
                    f'- **Medium:** {thresholds["medium"]} XP',
                    f'- **Hard:** {thresholds["hard"]} XP',
                    f'- **Deadly:** {thresholds["deadly"]} XP',
                    f'- **Adventuring Day Budget:** {thresholds["daily_budget"]} XP',
                ]
            )
        else:
            lines.append("_No party members recorded._")

        if state.party_inventory_highlights:
            lines.extend(["", "## Notable Party Loot & Key Items"])
            for item in state.party_inventory_highlights:
                lines.append(f"- {item}")
        if state.house_rules:
            lines.extend(["", "## Table House Rules"])
            for rule in state.house_rules:
                lines.append(f"- {rule}")
        return "\n".join(lines) + "\n"

    def _render_factions_md(self, state: campaign_models.CampaignState) -> str:
        lines = [f"# Factions & Clocks — {state.title}", ""]
        if not state.factions:
            lines.append("_No factions recorded yet._")
            return "\n".join(lines) + "\n"

        for faction in state.factions.values():
            lines.append(f"## {faction.name} (`{faction.faction_id}`)")
            lines.append(
                f"- **Disposition:** {faction.disposition_to_party.value}"
            )
            if faction.summary:
                lines.append(f"- **Summary:** {faction.summary}")
            if faction.goal:
                lines.append(f"- **Goal:** {faction.goal}")
            if faction.leader_npc_id:
                lines.append(f"- **Leader:** `{faction.leader_npc_id}`")
            if faction.clock_name:
                clock_bar = _format_clock(faction.clock_progress, faction.clock_max)
                lines.append(f"- **Clock — {faction.clock_name}:** `{clock_bar}`")
            if faction.resources:
                lines.append(f'- **Resources:** {", ".join(faction.resources)}')
            if faction.allies:
                lines.append(f'- **Allies:** {", ".join(faction.allies)}')
            if faction.rivals:
                lines.append(f'- **Rivals:** {", ".join(faction.rivals)}')
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    def _render_npcs_md(self, state: campaign_models.CampaignState) -> str:
        lines = [f"# NPCs — {state.title}", ""]
        if not state.npcs:
            lines.append("_No NPCs recorded yet._")
            return "\n".join(lines) + "\n"

        for npc in state.npcs.values():
            lines.append(f"## {npc.name} (`{npc.npc_id}`)")
            lines.append(
                f'- **Role:** {npc.role or "Unspecified"} | **Status:** '
                f"{npc.status.value} | **Attitude:** {npc.attitude.value}"
            )
            lines.append(
                f'- **Location:** `{npc.location_id or "unknown"}` | '
                f'**Faction:** `{npc.faction_id or "independent"}` | '
                f"**Stat Block:** `{npc.stat_block_ref}`"
            )
            if npc.personality:
                lines.append(f"- **Personality:** {npc.personality}")
            if npc.motivation:
                lines.append(f"- **Motivation:** {npc.motivation}")
            if npc.voice_cue:
                lines.append(f"- **Voice / Portrayal Cue:** {npc.voice_cue}")
            if npc.secret:
                lines.append(f"- **DM Secret:** {npc.secret}")
            if npc.notes:
                lines.append("- **Continuity Notes:**")
                for note in npc.notes:
                    lines.append(f"  - {note}")
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    def _render_locations_md(self, state: campaign_models.CampaignState) -> str:
        lines = [f"# Locations — {state.title}", ""]
        if not state.locations:
            lines.append("_No locations recorded yet._")
            return "\n".join(lines) + "\n"

        for loc in state.locations.values():
            current_badge = ""
            if loc.location_id == state.current_location_id:
                current_badge = " *(Party Here)*"
            lines.append(f"## {loc.name} (`{loc.location_id}`){current_badge}")
            lines.append(
                f"- **Type:** {loc.location_type} | **Region:** "
                f'{loc.region or "Unspecified"} | **Known to Party:** '
                f"{loc.known_to_party}"
            )
            if loc.controlling_faction_id:
                lines.append(
                    f"- **Controlling Faction:** `{loc.controlling_faction_id}`"
                )
            if loc.description:
                lines.append(f"- **Overview:** {loc.description}")
            if loc.atmosphere:
                lines.append(f"- **Atmosphere:** {loc.atmosphere}")
            if loc.notable_features:
                lines.append("- **Notable Features:**")
                for feature in loc.notable_features:
                    lines.append(f"  - {feature}")
            if loc.connected_location_ids:
                lines.append(
                    f'- **Connections:** {", ".join(loc.connected_location_ids)}'
                )
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    def _render_quests_md(self, state: campaign_models.CampaignState) -> str:
        lines = [f"# Quests & Adventure Threads — {state.title}", ""]
        if not state.quests:
            lines.append("_No quests recorded yet._")
            return "\n".join(lines) + "\n"

        status_order = (
            campaign_models.QuestStatus.ACTIVE,
            campaign_models.QuestStatus.RUMORED,
            campaign_models.QuestStatus.COMPLETED,
            campaign_models.QuestStatus.FAILED,
            campaign_models.QuestStatus.ABANDONED,
        )
        for status in status_order:
            matching = [
                quest
                for quest in state.quests.values()
                if quest.status == status
            ]
            if not matching:
                continue
            lines.append(f"## {status.value.title()} Quests")
            lines.append("")
            for quest in matching:
                lines.append(f"### {quest.title} (`{quest.quest_id}`)")
                if quest.summary:
                    lines.append(f"- **Summary:** {quest.summary}")
                if quest.stakes:
                    lines.append(f"- **Stakes:** {quest.stakes}")
                if quest.patron_npc_id:
                    lines.append(f"- **Patron:** `{quest.patron_npc_id}`")
                if quest.location_id:
                    lines.append(f"- **Location:** `{quest.location_id}`")
                if quest.reward_summary:
                    lines.append(f"- **Reward:** {quest.reward_summary}")
                if quest.milestones:
                    lines.append("- **Milestones:**")
                    for beat in quest.milestones:
                        marker = "x" if beat in quest.completed_milestones else " "
                        lines.append(f"  - [{marker}] {beat}")
                if quest.clues_discovered:
                    lines.append("- **Clues Discovered:**")
                    for clue in quest.clues_discovered:
                        lines.append(f"  - {clue}")
                lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    def _render_timeline_md(self, state: campaign_models.CampaignState) -> str:
        lines = [f"# Campaign Timeline & Clues — {state.title}", ""]
        lines.append("## World Events")
        if state.timeline:
            for event in state.timeline:
                date_tag = (
                    f" ({event.in_world_date})" if event.in_world_date else ""
                )
                lines.append(
                    f"- **Session {event.session_number}{date_tag} — "
                    f"{event.title}:** {event.summary}"
                )
        else:
            lines.append("_No world events recorded yet._")

        lines.extend(["", "## Unrevealed Secrets & Clues Pool"])
        if state.secrets_and_clues_pool:
            for clue in state.secrets_and_clues_pool:
                lines.append(f"- {clue}")
        else:
            lines.append("_No unrevealed clues queued._")

        if state.sessions:
            lines.extend(["", "## Session Recaps"])
            for rec in state.sessions:
                lines.append(f"### Session {rec.session_number}: {rec.title}")
                if rec.player_recap:
                    lines.append(rec.player_recap)
                if rec.hooks_for_next_session:
                    lines.append("")
                    lines.append("**Open Hooks:**")
                    for hook in rec.hooks_for_next_session:
                        lines.append(f"- {hook}")
                lines.append("")
        return "\n".join(lines).rstrip() + "\n"
