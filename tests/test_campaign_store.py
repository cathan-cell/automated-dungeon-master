"""Unit tests for CampaignStore persistence, diffing, snapshots, and export."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

from automated_dungeon_master import campaign_models
from automated_dungeon_master import campaign_store


class CampaignStoreTest(unittest.TestCase):

    def setUp(self):
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._campaign_dir = pathlib.Path(self._tmp.name)
        self._store = campaign_store.CampaignStore(self._campaign_dir)

    def test_create_campaign_writes_json_and_markdown_vault(self):
        state = self._store.create_campaign(
            title="Shattered Coast Chronicles",
            setting_name="Saltmere Reach",
            premise="A sunken lighthouse calls ships to ruin.",
            party_size=4,
            party_level=3,
        )
        self.assertEqual(1, state.schema_version)
        self.assertEqual("shattered_coast_chronicles", state.campaign_id)
        self.assertEqual(4, len(state.party))
        self.assertTrue(self._store.state_path.is_file())
        self.assertTrue((self._store.bible_dir / "INDEX.md").is_file())
        self.assertTrue((self._store.bible_dir / "party.md").is_file())
        party_md = (self._store.bible_dir / "party.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("Easy:** 300 XP", party_md)
        self.assertIn("Deadly:** 1600 XP", party_md)

    def test_upsert_entities_and_tick_faction_clock_preserves_history(self):
        self._store.create_campaign(
            title="Saltmere", party_size=4, party_level=3
        )
        self._store.upsert_location(
            name="Saltmere Harbor",
            region="Saltmere Reach",
            description="Fog-choked smuggling docks.",
            set_as_current=True,
        )
        self._store.upsert_faction(
            name="Drowned Choir",
            goal="Reignite the abyssal beacon.",
            clock_name="Beacon Awakening",
            clock_progress=2,
            clock_max=4,
        )
        self._store.upsert_npc(
            name="Harbormaster Corin",
            role="Dock Master",
            location_id="saltmere_harbor",
            faction_id="drowned_choir",
            attitude="suspicious",
            note="Met party at the customs house.",
        )
        updated_npc = self._store.upsert_npc(
            name="Harbormaster Corin",
            attitude="friendly",
            note="Party rescued his daughter.",
        )
        self.assertEqual(
            campaign_models.NpcAttitude.FRIENDLY, updated_npc.attitude
        )
        self.assertEqual(
            [
                "Met party at the customs house.",
                "Party rescued his daughter.",
            ],
            updated_npc.notes,
        )

        faction, completed = self._store.tick_faction_clock(
            faction_id="drowned_choir",
            delta=2,
            reason="Cult recovered the prism unchecked.",
        )
        self.assertTrue(completed)
        self.assertEqual(4, faction.clock_progress)

        reloaded = self._store.load()
        self.assertEqual(1, len(reloaded.timeline))
        self.assertIn("Beacon Awakening", reloaded.timeline[0].summary)

        hits = self._store.search_lore("corin daughter")
        self.assertEqual(1, len(hits))
        self.assertIn("Harbormaster Corin", hits[0])

        report = campaign_store.audit_continuity(reloaded)
        categories = [issue.category for issue in report.issues]
        self.assertIn("clock_ready", categories)

    def test_snapshots_rollback_and_state_diff(self):
        before = self._store.create_campaign(title="Snapshot Test")
        snap = self._store.create_snapshot(label="baseline")
        self.assertIsNotNone(snap)
        self.assertEqual(1, len(self._store.list_snapshots()))

        self._store.upsert_faction(
            name="Crimson Guild",
            clock_name="Heist Prep",
            clock_progress=2,
            clock_max=6,
        )
        self._store.add_secret_clue("The vault key is hidden in the belltower.")
        after = self._store.load()
        diff = campaign_store.diff_campaign_states(before, after)
        self.assertTrue(diff.has_changes)
        joined_diff = "\n".join(diff.changes)
        self.assertIn("Faction + Crimson Guild", joined_diff)
        self.assertIn("Clue Pool +", joined_diff)

        removed, remaining = self._store.consume_secret_clue("belltower")
        self.assertIn("belltower", removed or "")
        self.assertEqual([], remaining)

        assert snap is not None
        restored = self._store.rollback_to_snapshot(snap)
        self.assertEqual({}, restored.factions)
        self.assertEqual([], restored.secrets_and_clues_pool)

    def test_upsert_party_member_adds_and_levels_up(self):
        self._store.create_campaign(
            title="Party Test", party_size=1, party_level=2
        )
        added = self._store.upsert_party_member(
            name="Lyra",
            character_class="Bard",
            level=3,
            species="Half-Elf",
        )
        self.assertEqual(3, added.level)
        leveled = self._store.upsert_party_member(name="Lyra", level=4)
        self.assertEqual(4, leveled.level)
        self.assertEqual("Bard", leveled.character_class)

    def test_audit_continuity_detects_broken_references_and_dead_patron(self):
        self._store.create_campaign(title="Continuity Test")
        self._store.upsert_npc(
            name="Lord Vance",
            location_id="nonexistent_keep",
            status="dead",
        )
        self._store.upsert_quest(
            title="Retrieve the Signet",
            status="active",
            patron_npc_id="lord_vance",
        )
        report = campaign_store.audit_continuity(self._store.load())
        self.assertTrue(report.has_errors)
        categories = {issue.category for issue in report.issues}
        self.assertIn("broken_reference", categories)
        self.assertIn("npc_status_conflict", categories)

    def test_record_session_prep_and_recap_advances_campaign(self):
        self._store.create_campaign(title="Sea of Ash")
        prep_path = self._store.record_session_prep(
            session_number=1,
            title="The Fogbell Conspiracy",
            markdown_content="# Session 1: The Fogbell Conspiracy\n\nContent.",
        )
        self.assertTrue(prep_path.is_file())

        recap_path = self._store.record_session_recap(
            session_number=1,
            title="The Fogbell Conspiracy",
            player_recap="The heroes silenced the false fogbell.",
            dm_notes="Smugglers retreated to the eastern shoals.",
            markdown_content="# Session 1 Recap\n\nFull recap.",
            xp_awarded_per_pc=350,
            loot_awarded=["Brass Sextant"],
            hooks_for_next_session=["Track smugglers to East Shoals"],
            in_world_date="Day 3",
        )
        self.assertTrue(recap_path.is_file())

        state = self._store.load()
        self.assertEqual(1, state.current_session_number)
        self.assertEqual(2, state.next_session_number())
        self.assertEqual("Day 3", state.current_in_world_date)
        self.assertIn("Brass Sextant", state.party_inventory_highlights)
        self.assertEqual(1, len(state.sessions))
        self.assertEqual(350, state.sessions[0].xp_awarded_per_pc)

        hits = self._store.search_lore("fogbell")
        self.assertTrue(hits)


if __name__ == "__main__":
    unittest.main()
