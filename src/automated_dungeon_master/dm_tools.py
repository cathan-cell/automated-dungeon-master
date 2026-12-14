"""ADK function tools binding Campaign Bible operations, vector memory, and 5e rules."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from automated_dungeon_master import (
    campaign_models,
    campaign_store,
    dnd5e_rules,
    memory_store,
)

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

    Args:
        monsters_spec: Comma-separated encounter roster string.

    Returns:
        List of normalized monster specification dicts for
        ``dnd5e_rules.evaluate_encounter``.

    Raises:
        ValueError: If ``monsters_spec`` is empty or any token is malformed.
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
    """Parses a comma-separated list of character levels (e.g. '3,3,3,4').

    Args:
        party_levels_csv: Comma-separated character levels between 1 and 20.

    Returns:
        List of integer character levels.

    Raises:
        ValueError: If no levels are provided or any entry is non-numeric.
    """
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
    """Stateful collection of ADK function tools bound to a CampaignStore.

    Attributes:
        store: Backing CampaignStore read and updated by the tool methods.
        memory: Optional persistent vector / Vertex AI Search memory store for
            semantic lore retrieval.
    """

    def __init__(
        self,
        store: campaign_store.CampaignStore,
        *,
        memory: memory_store.CampaignMemoryStore | None = None,
    ):
        """Initializes the DM tool bundle bound to ``store`` and ``memory``.

        Args:
            store: Backing ``CampaignStore`` for structured Campaign Bible I/O.
            memory: Optional ``CampaignMemoryStore``; defaults to a local vector
                index (or Vertex AI Search when configured) rooted at
                ``store.campaign_dir``.
        """
        self.store = store
        self.memory = memory or memory_store.build_memory_store(
            store.campaign_dir
        )

    def lore_read_tools(self) -> Sequence[Callable[..., Any]]:
        """Returns read-only Campaign Bible and semantic memory inspection tools."""
        return (
            self.get_campaign_brief,
            self.get_entity_dossier,
            self.search_campaign_lore,
            self.semantic_search_memory,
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
        """Returns the canonical Campaign Bible brief, clocks, and party XP budget.

        Returns:
            Markdown summary of current campaign state, canonical entity IDs,
            open quests, faction progress clocks, recent sessions, and
            continuity alerts.
        """
        return campaign_store.render_campaign_brief(self.store.load())

    def get_entity_dossier(
        self, entity_type: str, entity_id: str
    ) -> dict[str, Any]:
        """Fetches the full canonical record for one NPC, faction, location, or quest.

        Args:
            entity_type: Category of entity to fetch; must be one of
                ``'npc'``, ``'faction'``, ``'location'``, or ``'quest'``.
            entity_id: Normalized entity ID or human-readable display name
                (slugified automatically).

        Returns:
            Structured result dictionary with ``ok``, ``entity_type``, and
            ``record`` on success, or ``ok=False`` with recovery hints on error.
        """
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
        """Performs exact keyword search across NPCs, factions, locations, quests, and recaps.

        Args:
            query: Case-insensitive whitespace-separated keyword(s) to match
                against Campaign Bible fields.

        Returns:
            Dictionary with ``ok``, ``query``, ``match_count``, and ranked
            ``matches`` list.
        """
        matches = list(self.store.search_lore(query))
        return _tool_ok(
            {
                "query": query,
                "match_count": len(matches),
                "matches": matches,
            }
        )

    def semantic_search_memory(
        self,
        query: str,
        top_k: int = 5,
        entity_type: str = "",
    ) -> dict[str, Any]:
        """Retrieves semantically relevant lore from the vector / Vertex AI memory store.

        Args:
            query: Natural-language question or topic to retrieve from campaign
                memory (e.g. ``"who controls the harbor smuggling lanes?"``).
            top_k: Maximum number of ranked memory hits to return (clamped to
                1..20, defaults to 5).
            entity_type: Optional memory filter such as ``'npc'``, ``'faction'``,
                ``'location'``, ``'quest'``, ``'timeline'``, ``'session'``,
                ``'clue'``, or ``'arc_summary'`` (empty string searches all).

        Returns:
            Dictionary with ``ok``, ``query``, ``hit_count``, and ranked
            ``hits`` containing ``doc_id``, ``title``, ``snippet``, and
            cosine similarity ``score``.
        """
        cleaned_query = query.strip()
        if not cleaned_query:
            return _tool_error(
                "query must not be empty.",
                hint="Provide a topic or question such as 'sunken lighthouse cult'.",
            )
        clamped_k = max(1, min(top_k, 20))
        hits = self.memory.semantic_search(
            cleaned_query, top_k=clamped_k, entity_type=entity_type
        )
        if not hits and self.store.exists():
            # Lazily populate the vector index on first semantic query.
            self.memory.index_campaign_state(self.store.load())
            hits = self.memory.semantic_search(
                cleaned_query, top_k=clamped_k, entity_type=entity_type
            )
        return _tool_ok(
            {
                "query": cleaned_query,
                "hit_count": len(hits),
                "hits": [hit.model_dump() for hit in hits],
            }
        )

    def audit_campaign_continuity(self) -> dict[str, Any]:
        """Audits the Campaign Bible for broken links, dead patrons, or full clocks.

        Returns:
            Serialized ``ContinuityReport`` dictionary with ``ok``,
            ``campaign_id``, and ``issues`` list.
        """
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
        """Updates top-level campaign metadata fields in the Campaign Bible.

        Args:
            setting_name: Setting or region name (empty string leaves unchanged).
            premise: Overarching campaign premise pitch (empty leaves unchanged).
            tone: Desired narrative tone such as ``'gritty intrigue'`` (empty
                leaves unchanged).
            central_tension: Core campaign conflict (empty leaves unchanged).
            current_in_world_date: Updated campaign calendar date stamp (empty
                leaves unchanged).
            current_location_id: Updated party location ID; slugified
                automatically (empty leaves unchanged).

        Returns:
            Dictionary confirming ``ok``, ``status``, ``campaign_id``, and
            updated overview fields.
        """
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
        """Adds or updates a player character (including level-ups) in the party.

        Args:
            name: Player character display name (case-insensitive match key).
            character_class: Primary class and optional subclass (empty
                preserves existing value on update).
            level: Character level between 1 and 20; ``None`` preserves the
                existing level on update (or defaults to 1 for a new PC).
            species: Character race/species (empty preserves existing value).
            background: Character background (empty preserves existing value).
            notes: Player goals, hooks, or abilities (empty preserves existing).

        Returns:
            Structured result dictionary containing ``ok`` and the persisted
            ``party_member`` record, or an error envelope with valid level hint.
        """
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
        """Creates or updates an NPC in the Campaign Bible.

        Args:
            name: Full in-world display name of the NPC (used to derive
                ``npc_id``).
            role: Social or narrative role (e.g. ``'Harbormaster'``, ``'Spy'``).
            location_id: Normalized location ID where the NPC resides (empty
                preserves existing value).
            faction_id: Normalized faction ID if affiliated (empty preserves
                existing value).
            status: Lifecycle status; one of ``'alive'``, ``'dead'``,
                ``'missing'``, ``'imprisoned'``, or ``'unknown'`` (empty
                preserves existing value).
            attitude: Disposition toward the party; one of ``'allied'``,
                ``'friendly'``, ``'neutral'``, ``'suspicious'``, or
                ``'hostile'`` (empty preserves existing value).
            personality: Concise behavioral traits and mannerisms.
            motivation: Immediate goal driving the NPC.
            secret: Hidden truth for DM eyes only.
            voice_cue: Brief table portrayal or dialogue cue.
            stat_block_ref: SRD 5.1 stat block ID (e.g. ``'guard'``,
                ``'bandit_captain'``).
            note: New chronological continuity note appended to ``npc.notes``.

        Returns:
            Structured dictionary containing ``ok`` and all persisted ``Npc``
            fields, or an error envelope listing valid status/attitude values.
        """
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
        """Creates or updates a Faction and its progress clock in the Campaign Bible.

        Omitted fields preserve existing values on update so partial edits never
        overwrite an active faction countdown clock.

        Args:
            name: Display name of the faction (used to derive ``faction_id``).
            summary: Brief overview of the faction's identity and influence.
            goal: Active strategic objective driving off-screen moves.
            leader_npc_id: Normalized ``npc_id`` of the faction leader if known.
            clock_name: Name of the faction's looming scheme or countdown clock.
            clock_progress: Filled clock segments (>= 0); ``None`` preserves
                existing progress on update (or defaults to 0 on create).
            clock_max: Total segments required for the clock to trigger (>= 1);
                ``None`` preserves existing max on update (or defaults to 6).
            disposition_to_party: Attitude toward the party; one of ``'allied'``,
                ``'friendly'``, ``'neutral'``, ``'suspicious'``, or ``'hostile'``.
            resources: Optional list of key assets, territory, or leverage to
                merge into the faction record; ``None`` adds none.

        Returns:
            Structured dictionary containing ``ok`` and the persisted
            ``Faction`` fields, or a recoverable error envelope.
        """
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
        """Advances or reduces an existing faction's progress clock.

        Args:
            faction_id: Existing faction ID or display name (slugified
                automatically).
            delta: Signed integer change to ``clock_progress`` (e.g. ``+1`` to
                advance or ``-1`` for a setback).
            reason: In-world explanation recorded to the campaign timeline when
                non-empty.

        Returns:
            Dictionary with ``ok``, updated ``faction`` fields, and boolean
            ``clock_completed``, or an error listing available faction IDs.
        """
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
        """Creates or updates a Location in the Campaign Bible.

        Args:
            name: Display name of the location (used to derive ``location_id``).
            region: Broader province or geographic region containing the site.
            location_type: Category such as ``'settlement'``, ``'dungeon'``, or
                ``'wilderness'`` (empty preserves existing type on update or
                defaults to ``'settlement'`` on create).
            description: Core evocative overview of the location.
            atmosphere: Sensory narration cues (sights, sounds, smells).
            notable_features: Optional list of landmarks or hazards to merge;
                ``None`` adds none.
            connected_location_ids: Optional list of neighboring location IDs to
                merge; ``None`` adds none.
            controlling_faction_id: Optional faction ID holding local sway.
            set_as_current: If True, sets the party's ``current_location_id`` to
                this location.

        Returns:
            Structured dictionary containing ``ok`` and the persisted
            ``Location`` fields, or a recoverable error envelope.
        """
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
        """Creates or updates a Quest thread in the Campaign Bible.

        Args:
            title: Short quest title (used to derive ``quest_id``).
            summary: Core objective and narrative premise.
            status: Lifecycle state; one of ``'rumored'``, ``'active'``,
                ``'completed'``, ``'failed'``, or ``'abandoned'`` (empty
                preserves existing state or defaults to ``'active'``).
            patron_npc_id: Optional ``npc_id`` of the quest patron.
            location_id: Optional primary ``location_id`` tied to the quest.
            faction_id: Optional primary ``faction_id`` tied to the quest.
            stakes: Consequences if the party succeeds or ignores the thread.
            milestones: Optional list of planned beats to merge; ``None`` adds
                none.
            completed_milestones: Optional list of beats achieved in play;
                ``None`` adds none.
            clues_discovered: Optional list of uncovered clues; ``None`` adds
                none.
            reward_summary: Promised or expected gold, favor, or magic items.

        Returns:
            Structured dictionary containing ``ok`` and the persisted ``Quest``
            fields, or an error listing valid quest statuses.
        """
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
        """Appends a canonical historical event to the campaign timeline.

        Args:
            title: Short headline summarizing what occurred.
            summary: Concise canonical description of the event and fallout.
            in_world_date: Optional calendar date stamp; empty string uses the
                campaign's current in-world date.
            involved_npc_ids: Optional list of participating ``npc_id`` values;
                ``None`` if none.
            involved_faction_ids: Optional list of impacted ``faction_id``
                values; ``None`` if none.
            location_id: Optional ``location_id`` where the event unfolded.

        Returns:
            Structured dictionary containing ``ok`` and the persisted
            ``WorldEvent`` record.
        """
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
        """Adds an unrevealed secret or clue to the DM's upcoming clue pool.

        Args:
            clue: Concrete 1-2 sentence secret or clue players can discover in
                future scenes.

        Returns:
            Dictionary with ``ok``, ``pool_size``, and the updated
            ``secrets_and_clues_pool`` list.
        """
        pool = self.store.add_secret_clue(clue)
        return _tool_ok({"pool_size": len(pool), "secrets_and_clues_pool": pool})

    def consume_secret_or_clue(self, clue_substring: str) -> dict[str, Any]:
        """Marks an unrevealed clue as discovered and removes it from the pool.

        Args:
            clue_substring: Case-insensitive phrase identifying the revealed
                clue to remove from the pool.

        Returns:
            Dictionary with ``ok``, ``removed_clue``, and
            ``remaining_pool_size``, or an error envelope if no clue matched.
        """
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
        """Looks up an SRD 5.1 monster's exact AC, HP, CR, XP, traits, and actions.

        Args:
            monster_name: Monster display name or normalized catalog ID (e.g.
                ``'Bandit Captain'`` or ``'bandit_captain'``).

        Returns:
            Dictionary with ``ok``, boolean ``found``, and ``monster`` stat
            block dictionary (or ``None`` when not found).
        """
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
        """Suggests SRD 5.1 monsters matching CR range, type, habitat, and role.

        Args:
            max_cr: Maximum inclusive numeric Challenge Rating (e.g. ``5.0``).
            min_cr: Minimum inclusive numeric Challenge Rating (e.g. ``0.25``).
            creature_type: Optional 5e creature type filter such as
                ``'humanoid'``, ``'undead'``, or ``'beast'``.
            environment: Optional habitat filter such as ``'dungeon'``,
                ``'urban'``, ``'forest'``, or ``'coastal'``.
            role: Optional tactical role filter such as ``'minion'``,
                ``'bruiser'``, ``'caster'``, ``'skirmisher'``, or ``'boss'``.
            limit: Maximum number of matching monsters to return (defaults to 8).

        Returns:
            Dictionary with ``ok``, ``count``, and ``monsters`` list sorted by
            ascending CR and name.
        """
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
        """Calculates 5e encounter XP budget, difficulty, and tactical warnings.

        Args:
            monsters_spec: Comma-separated encounter roster such as
                ``'goblin:4,bugbear:1'`` or custom CR syntax
                ``'shadow_knight@cr4:1,cultist:3'``.
            party_levels_csv: Optional comma-separated PC levels (e.g.
                ``'3,3,3,4'``); when empty, reads the active party from the
                Campaign Bible.

        Returns:
            Serialized ``EncounterEvaluation`` dictionary with exact XP math,
            difficulty tier, daily budget percentage, and tactical warnings.
        """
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
        """Checks a custom monster's stats against CR 0..20 balance benchmarks.

        Args:
            name: Display name of the custom homebrew creature.
            challenge_rating: Claimed 5e Challenge Rating string (``'0'``
                through ``'20'``, including ``'1/8'``, ``'1/4'``, ``'1/2'``).
            armor_class: Proposed Armor Class integer.
            hit_points: Proposed average hit points integer.
            attack_bonus: Proposed primary attack bonus integer.
            damage_per_round: Expected average damage output per round.

        Returns:
            Serialized ``MonsterValidationResult`` indicating ``in_band``,
            reference benchmarks, and any balance outlier ``findings``.
        """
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
        """Generates a CR-tier appropriate 5e treasure parcel.

        Args:
            challenge_rating: Representative encounter or boss CR string (e.g.
                ``'1/4'``, ``'2'``, or ``'5'``).
            is_hoard: Set to True for a boss or dungeon hoard parcel; False for
                individual creature pocket loot.

        Returns:
            Serialized ``TreasureAward`` dictionary with ``tier``, ``coins``,
            ``valuables``, and ``magic_item_guidance``.
        """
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
        """Returns the standard 5e skill check Difficulty Class (DC) ladder.

        Returns:
            Dictionary with ``ok`` and ``standard_dcs`` mapping difficulty
            labels (``very_easy`` through ``nearly_impossible``) to integer DCs.
        """
        return _tool_ok({"standard_dcs": dict(dnd5e_rules.STANDARD_SKILL_DCS)})

    def roll_dice(
        self,
        expression: str,
        mode: str = "normal",
    ) -> dict[str, Any]:
        """Rolls polyhedral dice in standard notation (e.g. '1d20+5', '2d6+3').

        Args:
            expression: Dice notation string in ``NdM[+/-K]`` format (e.g.
                ``'1d20+5'``, ``'2d6+3'``, or ``'d8'``).
            mode: Roll mode; one of ``'normal'``, ``'advantage'``, or
                ``'disadvantage'`` (defaults to ``'normal'``).

        Returns:
            Serialized ``DiceRollResult`` dictionary containing kept ``rolls``,
            ``discarded_rolls``, ``modifier``, and final ``total``.
        """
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
