"""Structured Pydantic data models for the D&D 5e Campaign Bible."""

from __future__ import annotations

import enum
import re

import pydantic

_NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9]+")


def slugify_id(raw_name: str) -> str:
    """Converts a human-readable entity name into a normalized snake_case ID.

    Args:
        raw_name: Display name or raw identifier string.

    Returns:
        Normalized lowercase snake_case identifier.

    Raises:
        ValueError: If the name contains no alphanumeric characters.
    """
    normalized = _NON_ALNUM_PATTERN.sub("_", raw_name.strip().lower()).strip("_")
    if not normalized:
        raise ValueError(f"Cannot derive an entity ID from {raw_name!r}.")
    return normalized


class NpcStatus(enum.StrEnum):
    """Lifecycle status of an NPC in the campaign world."""

    ALIVE = "alive"
    DEAD = "dead"
    MISSING = "missing"
    IMPRISONED = "imprisoned"
    UNKNOWN = "unknown"


class NpcAttitude(enum.StrEnum):
    """Current disposition of an NPC or faction toward the adventuring party."""

    ALLIED = "allied"
    FRIENDLY = "friendly"
    NEUTRAL = "neutral"
    SUSPICIOUS = "suspicious"
    HOSTILE = "hostile"


class QuestStatus(enum.StrEnum):
    """Tracking state of a campaign quest or adventure thread."""

    RUMORED = "rumored"
    ACTIVE = "active"
    COMPLETED = "completed"
    FAILED = "failed"
    ABANDONED = "abandoned"


class EncounterDifficulty(enum.StrEnum):
    """D&D 5e encounter difficulty tier."""

    TRIVIAL = "trivial"
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    DEADLY = "deadly"


class PartyMember(pydantic.BaseModel):
    """Player character tracked in the campaign roster."""

    name: str = pydantic.Field(min_length=1)
    character_class: str = "Adventurer"
    level: int = pydantic.Field(default=1, ge=1, le=20)
    species: str = "Human"
    background: str = ""
    notes: str = ""


class Npc(pydantic.BaseModel):
    """Non-player character persisted in the Campaign Bible."""

    npc_id: str = pydantic.Field(min_length=1)
    name: str = pydantic.Field(min_length=1)
    role: str = ""
    location_id: str = ""
    faction_id: str = ""
    status: NpcStatus = NpcStatus.ALIVE
    attitude: NpcAttitude = NpcAttitude.NEUTRAL
    personality: str = ""
    motivation: str = ""
    secret: str = ""
    voice_cue: str = ""
    stat_block_ref: str = "commoner"
    last_seen_session: int = pydantic.Field(default=0, ge=0)
    notes: list[str] = pydantic.Field(default_factory=list)


class Faction(pydantic.BaseModel):
    """Organization or power group advancing its own agenda between sessions."""

    faction_id: str = pydantic.Field(min_length=1)
    name: str = pydantic.Field(min_length=1)
    summary: str = ""
    goal: str = ""
    leader_npc_id: str = ""
    clock_name: str = ""
    clock_progress: int = pydantic.Field(default=0, ge=0)
    clock_max: int = pydantic.Field(default=6, ge=1)
    resources: list[str] = pydantic.Field(default_factory=list)
    allies: list[str] = pydantic.Field(default_factory=list)
    rivals: list[str] = pydantic.Field(default_factory=list)
    disposition_to_party: NpcAttitude = NpcAttitude.NEUTRAL


class Location(pydantic.BaseModel):
    """Settlement, dungeon, landmark, or region in the campaign setting."""

    location_id: str = pydantic.Field(min_length=1)
    name: str = pydantic.Field(min_length=1)
    region: str = ""
    location_type: str = "settlement"
    description: str = ""
    atmosphere: str = ""
    notable_features: list[str] = pydantic.Field(default_factory=list)
    connected_location_ids: list[str] = pydantic.Field(default_factory=list)
    controlling_faction_id: str = ""
    known_to_party: bool = True
    visited_sessions: list[int] = pydantic.Field(default_factory=list)


class Quest(pydantic.BaseModel):
    """Active, rumored, or resolved adventure thread."""

    quest_id: str = pydantic.Field(min_length=1)
    title: str = pydantic.Field(min_length=1)
    summary: str = ""
    status: QuestStatus = QuestStatus.ACTIVE
    patron_npc_id: str = ""
    location_id: str = ""
    faction_id: str = ""
    stakes: str = ""
    milestones: list[str] = pydantic.Field(default_factory=list)
    completed_milestones: list[str] = pydantic.Field(default_factory=list)
    clues_discovered: list[str] = pydantic.Field(default_factory=list)
    reward_summary: str = ""


class WorldEvent(pydantic.BaseModel):
    """Canonical historical event recorded in the campaign timeline."""

    session_number: int = pydantic.Field(ge=0)
    title: str = pydantic.Field(min_length=1)
    summary: str = pydantic.Field(min_length=1)
    in_world_date: str = ""
    involved_npc_ids: list[str] = pydantic.Field(default_factory=list)
    involved_faction_ids: list[str] = pydantic.Field(default_factory=list)
    location_id: str = ""


class SessionRecord(pydantic.BaseModel):
    """Metadata and summary for a single planned or played session."""

    session_number: int = pydantic.Field(ge=1)
    title: str = pydantic.Field(min_length=1)
    in_world_date: str = ""
    prep_file: str = ""
    recap_file: str = ""
    player_recap: str = ""
    dm_notes: str = ""
    xp_awarded_per_pc: int = pydantic.Field(default=0, ge=0)
    loot_awarded: list[str] = pydantic.Field(default_factory=list)
    hooks_for_next_session: list[str] = pydantic.Field(default_factory=list)


class ContinuityIssue(pydantic.BaseModel):
    """Single continuity warning or error detected in the Campaign Bible."""

    severity: str = pydantic.Field(pattern=r"^(warning|error)$")
    category: str = pydantic.Field(min_length=1)
    message: str = pydantic.Field(min_length=1)


class ContinuityReport(pydantic.BaseModel):
    """Aggregate result of auditing a CampaignState for lore consistency."""

    campaign_id: str
    issues: list[ContinuityIssue] = pydantic.Field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        """Whether at least one error-level continuity issue was found."""
        return any(issue.severity == "error" for issue in self.issues)


class StructuredRecap(pydantic.BaseModel):
    """Schema-validated post-session recap produced by the Recap Formatter agent."""

    episode_title: str = pydantic.Field(min_length=1)
    player_recap: str = pydantic.Field(min_length=1)
    dm_continuity_notes: str = ""
    off_screen_updates: list[str] = pydantic.Field(default_factory=list)
    hooks_for_next_session: list[str] = pydantic.Field(default_factory=list)


class ContinuityAuditVerdict(pydantic.BaseModel):
    """Schema-validated continuity verdict driving the prep revision loop."""

    passed: bool = True
    confirmed_anchors: list[str] = pydantic.Field(default_factory=list)
    blocking_issues: list[str] = pydantic.Field(default_factory=list)
    warnings: list[str] = pydantic.Field(default_factory=list)
    clocks_to_watch: list[str] = pydantic.Field(default_factory=list)
    revision_instructions: str = ""


class StateDiffSummary(pydantic.BaseModel):
    """Human-readable diff between two CampaignState snapshots."""

    changes: list[str] = pydantic.Field(default_factory=list)

    @property
    def has_changes(self) -> bool:
        """Whether any canonical campaign fields changed."""
        return bool(self.changes)


class CampaignState(pydantic.BaseModel):
    """Canonical persistent state for an entire D&D 5e campaign."""

    schema_version: int = pydantic.Field(default=1, ge=1)
    campaign_id: str = pydantic.Field(min_length=1)
    title: str = pydantic.Field(min_length=1)
    ruleset: str = "dnd_5e_2014_srd_5_1"
    setting_name: str = ""
    premise: str = ""
    tone: str = "heroic fantasy"
    central_tension: str = ""
    current_in_world_date: str = "Day 1"
    current_location_id: str = ""
    current_session_number: int = pydantic.Field(default=0, ge=0)
    party: list[PartyMember] = pydantic.Field(default_factory=list)
    npcs: dict[str, Npc] = pydantic.Field(default_factory=dict)
    factions: dict[str, Faction] = pydantic.Field(default_factory=dict)
    locations: dict[str, Location] = pydantic.Field(default_factory=dict)
    quests: dict[str, Quest] = pydantic.Field(default_factory=dict)
    timeline: list[WorldEvent] = pydantic.Field(default_factory=list)
    sessions: list[SessionRecord] = pydantic.Field(default_factory=list)
    secrets_and_clues_pool: list[str] = pydantic.Field(default_factory=list)
    party_inventory_highlights: list[str] = pydantic.Field(default_factory=list)
    house_rules: list[str] = pydantic.Field(default_factory=list)

    def party_levels(self) -> list[int]:
        """Returns the list of player character levels in the current party."""
        return [member.level for member in self.party]

    def next_session_number(self) -> int:
        """Returns the next sequential session number to prepare."""
        highest_recorded = max(
            (record.session_number for record in self.sessions),
            default=0,
        )
        return max(self.current_session_number, highest_recorded) + 1
