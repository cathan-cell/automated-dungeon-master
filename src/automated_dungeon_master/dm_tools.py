"""ADK function tools binding Campaign Bible operations and 5e rules."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import re
from typing import Any

from automated_dungeon_master import campaign_models
from automated_dungeon_master import campaign_store
from automated_dungeon_master import dnd5e_rules

_MONSTER_TOKEN_PATTERN = re.compile(
    r"^\s*([^:@]+?)(?:@cr([0-9/]+))?(?::(\d+))?\s*$",
    re.IGNORECASE,
)

_VALID_NPC_STATUSES = tuple(item.value for item in campaign_models.NpcStatus)
_VALID_ATTITUDES = tuple(item.value for item in campaign_models.NpcAttitude)
_VALID_QUEST_STATUSES = tuple(
    item.value for item in campaign_models.QuestStatus
)


def _tool_ok(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Wraps a successful tool payload with an explicit ok=True flag."""
    return {"ok": True, **payload}


def _tool_error(error: str, *, hint: str = "") -> dict[str, Any]:
    """Returns a structured recoverable error envelope for LLM tool calls."""
    result: dict[str, Any] = {"ok": False, "error": error}
    if hint:
        result["hint"] = hint
    return result


def parse_monsters_spec(monsters_spec: str) -> list[dict[str, str | int]]:
    """Parses a compact monster list string into encounter evaluation specs.

    Accepts comma-separated tokens in the form:
    - ``goblin:4,bugbear:1`` (SRD monster IDs with optional count, default 1)
    - ``shadow_knight@cr4:1,cultist:3`` (custom creature with explicit CR)
    """
    tokens = [part.strip() for part in monsters_spec.split(",") if part.strip()]
    if not tokens:
        raise ValueError(
            'monsters_spec must contain at least one entry like "goblin:4".'
        )
    parsed: list[dict[str, str | int]] = []
    for token in tokens:
        match = _MONSTER_TOKEN_PATTERN.match(token)
        if match is None:
            raise ValueError(
                f'Invalid monster token {token!r}; expected "name[:count]" or '
                '"name@crX[:count]".'
            )
        raw_name, cr_override, count_str = match.groups()
        count = int(count_str) if count_str else 1
        entry: dict[str, str | int] = {"name": raw_name.strip(), "count": count}
        if cr_override:
            entry["cr"] = cr_override.strip()
        else:
            entry["monster_id"] = raw_name.strip()
        parsed.append(entry)
    return parsed


def parse_party_levels_csv(party_levels_csv: str) -> list[int]:
    """Parses a comma-separated list of character levels (e.g. '3,3,3,4')."""
    levels: list[int] = []
    for raw_part in party_levels_csv.split(","):
        cleaned = raw_part.strip()
        if not cleaned:
            continue
        levels.append(int(cleaned))
    if not levels:
        raise ValueError("party_levels_csv must include at least one level.")
    return levels


class DmToolBundle:
    """Stateful collection of ADK function tools bound to one CampaignStore."""

    def __init__(self, store: campaign_store.CampaignStore):
        """Initializes the DM tool bundle bound to store."""
        self.store = store

    def lore_read_tools(self) -> Sequence[Callable[..., Any]]:
        """Returns read-only Campaign Bible inspection tools."""
        return (
            self.get_campaign_brief,
            self.get_entity_dossier,
            self.search_campaign_lore,
            self.audit_campaign_continuity,
        )

    def bible_write_tools(self) -> Sequence[Callable[..., Any]]:
        """Returns Campaign Bible persistence and continuity mutation tools."""
        return (
            self.update_campaign_overview,
            self.upsert_party_member,
            self.upsert_npc,
            self.upsert_faction,
            self.advance_faction_clock,
            self.upsert_location,
            self.upsert_quest,
            self.record_world_event,
            self.add_secret_or_clue,
            self.consume_secret_or_clue,
        )

    def dnd5e_mechanics_tools(self) -> Sequence[Callable[..., Any]]:
        """Returns deterministic 5e (SRD 5.1) calculation tools."""
        return (
            self.lookup_srd_monster,
            self.suggest_srd_monsters,
            self.evaluate_encounter_difficulty,
            self.validate_custom_monster,
            self.generate_treasure_award,
            self.get_skill_dc_guidance,
            self.roll_dice,
        )

    def all_tools(self) -> Sequence[Callable[..., Any]]:
        """Returns all DM tools for coordinator or general-purpose agents."""
        return (
            *self.lore_read_tools(),
            *self.bible_write_tools(),
            *self.dnd5e_mechanics_tools(),
        )

    def get_campaign_brief(self) -> str:
        """Returns the canonical Campaign Bible brief, clocks, and party XP budget."""
        return campaign_store.render_campaign_brief(self.store.load())

    def get_entity_dossier(
        self, entity_type: str, entity_id: str
    ) -> dict[str, Any]:
        """Fetches the full canonical record for one NPC, faction, location, or quest."""
        kind = entity_type.strip().lower()
        state = self.store.load()
        collections_by_kind = {
            "npc": state.npcs,
            "faction": state.factions,
            "location": state.locations,
            "quest": state.quests,
        }
        if kind not in collections_by_kind:
            return _tool_error(
                f"Unknown entity_type {entity_type!r}.",
                hint="Use one of: npc, faction, location, quest.",
            )
        try:
            resolved_id = campaign_models.slugify_id(entity_id)
        except ValueError as err:
            return _tool_error(str(err))

        table = collections_by_kind[kind]
        record = table.get(resolved_id)
        if record is None:
            return _tool_error(
                f"{kind} {entity_id!r} not found.",
                hint=(
                    f'Available {kind} IDs: {", ".join(sorted(table)) or "(none)"}'
                ),
            )
        return _tool_ok({"entity_type": kind, "record": record.model_dump()})

    def search_campaign_lore(self, query: str) -> dict[str, Any]:
        """Searches NPCs, factions, locations, quests, timeline, and recaps."""
        matches = list(self.store.search_lore(query))
        return _tool_ok(
            {
                "query": query,
                "match_count": len(matches),
                "matches": matches,
            }
        )

    def audit_campaign_continuity(self) -> dict[str, Any]:
        """Audits the Campaign Bible for broken links, dead patrons, or full clocks."""
        report = campaign_store.audit_continuity(self.store.load())
        return _tool_ok(report.model_dump())

    def update_campaign_overview(
        self,
        setting_name: str = "",
        premise: str = "",
        tone: str = "",
        central_tension: str = "",
        current_in_world_date: str = "",
        current_location_id: str = "",
    ) -> dict[str, Any]:
        """Updates top-level campaign metadata fields in the Campaign Bible."""
        try:
            state = self.store.load()
            updates: dict[str, Any] = {}
            if setting_name.strip():
                updates["setting_name"] = setting_name.strip()
            if premise.strip():
                updates["premise"] = premise.strip()
            if tone.strip():
                updates["tone"] = tone.strip()
            if central_tension.strip():
                updates["central_tension"] = central_tension.strip()
            if current_in_world_date.strip():
                updates["current_in_world_date"] = current_in_world_date.strip()
            if current_location_id.strip():
                updates["current_location_id"] = campaign_models.slugify_id(
                    current_location_id
                )
            updated = state.model_copy(update=updates)
            self.store.save(updated)
            return _tool_ok(
                {
                    "status": "updated",
                    "campaign_id": updated.campaign_id,
                    "setting_name": updated.setting_name,
                    "current_in_world_date": updated.current_in_world_date,
                    "current_location_id": updated.current_location_id,
                }
            )
        except ValueError as err:
            return _tool_error(str(err))

    def upsert_party_member(
        self,
        name: str,
        character_class: str = "",
        level: int | None = None,
        species: str = "",
        background: str = "",
        notes: str = "",
    ) -> dict[str, Any]:
        """Adds or updates a player character (including level-ups) in the party."""
        try:
            member = self.store.upsert_party_member(
                name=name,
                character_class=character_class,
                level=level,
                species=species,
                background=background,
                notes=notes,
            )
            return _tool_ok({"party_member": member.model_dump()})
        except ValueError as err:
            return _tool_error(
                str(err), hint="level must be an integer between 1 and 20."
            )

    def upsert_npc(
        self,
        name: str,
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
    ) -> dict[str, Any]:
        """Creates or updates an NPC in the Campaign Bible."""
        try:
            npc = self.store.upsert_npc(
                name=name,
                role=role,
                location_id=location_id,
                faction_id=faction_id,
                status=status,
                attitude=attitude,
                personality=personality,
                motivation=motivation,
                secret=secret,
                voice_cue=voice_cue,
                stat_block_ref=stat_block_ref,
                note=note,
            )
            return _tool_ok(npc.model_dump())
        except ValueError as err:
            return _tool_error(
                str(err),
                hint=(
                    f'Valid status: {", ".join(_VALID_NPC_STATUSES)}. '
                    f'Valid attitude: {", ".join(_VALID_ATTITUDES)}.'
                ),
            )

    def upsert_faction(
        self,
        name: str,
        summary: str = "",
        goal: str = "",
        leader_npc_id: str = "",
        clock_name: str = "",
        clock_progress: int | None = None,
        clock_max: int | None = None,
        disposition_to_party: str = "",
        resources: list[str] | None = None,
    ) -> dict[str, Any]:
        """Creates or updates a Faction and its progress clock in the Campaign Bible."""
        try:
            faction = self.store.upsert_faction(
                name=name,
                summary=summary,
                goal=goal,
                leader_npc_id=leader_npc_id,
                clock_name=clock_name,
                clock_progress=clock_progress,
                clock_max=clock_max,
                disposition_to_party=disposition_to_party,
                resources=resources or (),
            )
            return _tool_ok(faction.model_dump())
        except ValueError as err:
            return _tool_error(
                str(err),
                hint=f'Valid disposition_to_party: {", ".join(_VALID_ATTITUDES)}.',
            )

    def advance_faction_clock(
        self,
        faction_id: str,
        delta: int,
        reason: str = "",
    ) -> dict[str, Any]:
        """Advances or reduces an existing faction's progress clock."""
        try:
            faction, completed = self.store.tick_faction_clock(
                faction_id=faction_id,
                delta=delta,
                reason=reason,
            )
            return _tool_ok(
                {
                    "faction": faction.model_dump(),
                    "clock_completed": completed,
                }
            )
        except (KeyError, ValueError) as err:
            available = sorted(self.store.load().factions)
            return _tool_error(
                str(err),
                hint=f'Existing faction IDs: {", ".join(available) or "(none)"}',
            )

    def upsert_location(
        self,
        name: str,
        region: str = "",
        location_type: str = "",
        description: str = "",
        atmosphere: str = "",
        notable_features: list[str] | None = None,
        connected_location_ids: list[str] | None = None,
        controlling_faction_id: str = "",
        set_as_current: bool = False,
    ) -> dict[str, Any]:
        """Creates or updates a Location in the Campaign Bible."""
        try:
            location = self.store.upsert_location(
                name=name,
                region=region,
                location_type=location_type,
                description=description,
                atmosphere=atmosphere,
                notable_features=notable_features or (),
                connected_location_ids=connected_location_ids or (),
                controlling_faction_id=controlling_faction_id,
                set_as_current=set_as_current,
            )
            return _tool_ok(location.model_dump())
        except ValueError as err:
            return _tool_error(str(err))

    def upsert_quest(
        self,
        title: str,
        summary: str = "",
        status: str = "",
        patron_npc_id: str = "",
        location_id: str = "",
        faction_id: str = "",
        stakes: str = "",
        milestones: list[str] | None = None,
        completed_milestones: list[str] | None = None,
        clues_discovered: list[str] | None = None,
        reward_summary: str = "",
    ) -> dict[str, Any]:
        """Creates or updates a Quest thread in the Campaign Bible."""
        try:
            quest = self.store.upsert_quest(
                title=title,
                summary=summary,
                status=status,
                patron_npc_id=patron_npc_id,
                location_id=location_id,
                faction_id=faction_id,
                stakes=stakes,
                milestones=milestones or (),
                completed_milestones=completed_milestones or (),
                clues_discovered=clues_discovered or (),
                reward_summary=reward_summary,
            )
            return _tool_ok(quest.model_dump())
        except ValueError as err:
            return _tool_error(
                str(err),
                hint=f'Valid status: {", ".join(_VALID_QUEST_STATUSES)}.',
            )

    def record_world_event(
        self,
        title: str,
        summary: str,
        in_world_date: str = "",
        involved_npc_ids: list[str] | None = None,
        involved_faction_ids: list[str] | None = None,
        location_id: str = "",
    ) -> dict[str, Any]:
        """Appends a canonical historical event to the campaign timeline."""
        try:
            event = self.store.record_world_event(
                title=title,
                summary=summary,
                in_world_date=in_world_date,
                involved_npc_ids=involved_npc_ids or (),
                involved_faction_ids=involved_faction_ids or (),
                location_id=location_id,
            )
            return _tool_ok(event.model_dump())
        except ValueError as err:
            return _tool_error(str(err))

    def add_secret_or_clue(self, clue: str) -> dict[str, Any]:
        """Adds an unrevealed secret or clue to the DM's upcoming clue pool."""
        pool = self.store.add_secret_clue(clue)
        return _tool_ok({"pool_size": len(pool), "secrets_and_clues_pool": pool})

    def consume_secret_or_clue(self, clue_substring: str) -> dict[str, Any]:
        """Marks an unrevealed clue as discovered and removes it from the pool."""
        removed, remaining = self.store.consume_secret_clue(clue_substring)
        if removed is None:
            return _tool_error(
                f"No unrevealed clue matched {clue_substring!r}.",
                hint=f"Current pool size: {len(remaining)}.",
            )
        return _tool_ok(
            {
                "removed_clue": removed,
                "remaining_pool_size": len(remaining),
            }
        )

    def lookup_srd_monster(self, monster_name: str) -> dict[str, Any]:
        """Looks up an SRD 5.1 monster's exact AC, HP, CR, XP, traits, and actions."""
        monster = dnd5e_rules.lookup_srd_monster(monster_name)
        if monster is None:
            return _tool_ok(
                {"found": False, "query": monster_name, "monster": None}
            )
        return _tool_ok({"found": True, "monster": monster.model_dump()})

    def suggest_srd_monsters(
        self,
        max_cr: float = 5.0,
        min_cr: float = 0.0,
        creature_type: str = "",
        environment: str = "",
        role: str = "",
        limit: int = 8,
    ) -> dict[str, Any]:
        """Suggests SRD 5.1 monsters matching CR range, type, habitat, and role."""
        matches = dnd5e_rules.suggest_srd_monsters(
            min_cr=min_cr,
            max_cr=max_cr,
            creature_type=creature_type,
            environment=environment,
            role=role,
            limit=limit,
        )
        return _tool_ok(
            {
                "count": len(matches),
                "monsters": [monster.model_dump() for monster in matches],
            }
        )

    def evaluate_encounter_difficulty(
        self,
        monsters_spec: str,
        party_levels_csv: str = "",
    ) -> dict[str, Any]:
        """Calculates 5e encounter XP budget, difficulty, and tactical warnings."""
        try:
            if party_levels_csv.strip():
                party_levels = parse_party_levels_csv(party_levels_csv)
            else:
                party_levels = self.store.load().party_levels()
            specs = parse_monsters_spec(monsters_spec)
            evaluation = dnd5e_rules.evaluate_encounter(party_levels, specs)
            return _tool_ok(evaluation.model_dump())
        except ValueError as err:
            return _tool_error(
                str(err),
                hint=(
                    'Use SRD IDs like "goblin:4,bugbear:1" or custom CR syntax '
                    'like "tide_warden@cr4:1".'
                ),
            )

    def validate_custom_monster(
        self,
        name: str,
        challenge_rating: str,
        armor_class: int,
        hit_points: int,
        attack_bonus: int,
        damage_per_round: int,
    ) -> dict[str, Any]:
        """Checks a custom monster's stats against CR 0..20 balance benchmarks."""
        try:
            result = dnd5e_rules.validate_custom_monster(
                name=name,
                challenge_rating=challenge_rating,
                armor_class=armor_class,
                hit_points=hit_points,
                attack_bonus=attack_bonus,
                damage_per_round=damage_per_round,
            )
            return _tool_ok(result.model_dump())
        except ValueError as err:
            return _tool_error(str(err), hint="Provide a CR between 0 and 20.")

    def generate_treasure_award(
        self,
        challenge_rating: str,
        is_hoard: bool = False,
    ) -> dict[str, Any]:
        """Generates a CR-tier appropriate 5e treasure parcel."""
        try:
            award = dnd5e_rules.generate_treasure_award(
                challenge_rating, is_hoard=is_hoard
            )
            return _tool_ok(award.model_dump())
        except ValueError as err:
            return _tool_error(
                str(err), hint='Use a valid 5e CR like "1/4" or "5".'
            )

    def get_skill_dc_guidance(self) -> dict[str, Any]:
        """Returns the standard 5e skill check DC ladder."""
        return _tool_ok({"standard_dcs": dict(dnd5e_rules.STANDARD_SKILL_DCS)})

    def roll_dice(
        self,
        expression: str,
        mode: str = "normal",
    ) -> dict[str, Any]:
        """Rolls polyhedral dice in standard notation (e.g. '1d20+5', '2d6+3')."""
        try:
            return _tool_ok(
                dnd5e_rules.roll_dice(expression, mode=mode).model_dump()
            )
        except ValueError as err:
            return _tool_error(
                str(err),
                hint=(
                    'Use NdM[+/-K] like "2d6+3" and mode '
                    "normal/advantage/disadvantage."
                ),
            )
