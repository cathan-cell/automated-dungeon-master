"""Unit tests for ADK function tools in DmToolBundle."""

from __future__ import annotations

import inspect
import pathlib
import tempfile
import unittest

from automated_dungeon_master import campaign_store, dm_tools


class DmToolsTest(unittest.TestCase):

    def setUp(self):
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        campaign_dir = pathlib.Path(self._tmp.name)
        self._store = campaign_store.CampaignStore(campaign_dir)
        self._store.create_campaign(
            title="Ironbound Marches",
            party_size=4,
            party_level=3,
        )
        self._bundle = dm_tools.DmToolBundle(self._store)

    def test_parse_monsters_spec(self):
        cases = (
            (
                "bugbear",
                [{"name": "bugbear", "monster_id": "bugbear", "count": 1}],
            ),
            (
                "goblin:4, bugbear:1",
                [
                    {"name": "goblin", "monster_id": "goblin", "count": 4},
                    {"name": "bugbear", "monster_id": "bugbear", "count": 1},
                ],
            ),
            (
                "ash_warden@cr4:1,cultist:2",
                [
                    {"name": "ash_warden", "cr": "4", "count": 1},
                    {"name": "cultist", "monster_id": "cultist", "count": 2},
                ],
            ),
        )
        for spec, expected in cases:
            with self.subTest(spec=spec):
                self.assertEqual(expected, dm_tools.parse_monsters_spec(spec))

    def test_evaluate_encounter_uses_campaign_party_by_default(self):
        result = self._bundle.evaluate_encounter_difficulty("goblin:4,bugbear:1")
        self.assertTrue(result["ok"])
        self.assertEqual([3, 3, 3, 3], result["party_levels"])
        self.assertEqual("medium", result["difficulty"])
        self.assertEqual(800, result["adjusted_xp"])

    def test_partial_upserts_preserve_faction_clock_and_location_type(self):
        self._bundle.upsert_location(
            name="Ashen Watchtower",
            location_type="dungeon",
            description="Collapsed signal tower.",
        )
        updated_loc = self._bundle.upsert_location(
            name="Ashen Watchtower",
            description="Now occupied by cult scouts.",
        )
        self.assertTrue(updated_loc["ok"])
        self.assertEqual("dungeon", updated_loc["location_type"])

        self._bundle.upsert_faction(
            name="Iron Syndicate",
            goal="Control toll roads.",
            clock_name="Toll Fortification",
            clock_progress=3,
            clock_max=8,
        )
        updated_fac = self._bundle.upsert_faction(
            name="Iron Syndicate",
            goal="Seize the mountain pass.",
        )
        self.assertTrue(updated_fac["ok"])
        self.assertEqual(3, updated_fac["clock_progress"])
        self.assertEqual(8, updated_fac["clock_max"])

    def test_recoverable_error_envelopes_on_bad_tool_arguments(self):
        bad_clock = self._bundle.advance_faction_clock("unknown_faction", 1)
        self.assertFalse(bad_clock["ok"])
        self.assertIn("not found", bad_clock["error"])

        bad_status = self._bundle.upsert_npc(name="Mira", status="wounded")
        self.assertFalse(bad_status["ok"])
        self.assertIn("Valid status", bad_status["hint"])

        bad_enc = self._bundle.evaluate_encounter_difficulty("unknown_beast:2")
        self.assertFalse(bad_enc["ok"])
        self.assertIn("not in SRD catalog", bad_enc["error"])

        bad_dossier = self._bundle.get_entity_dossier("npc", "ghost_king")
        self.assertFalse(bad_dossier["ok"])

    def test_bible_mutation_dossier_clue_and_party_tools_round_trip(self):
        self._bundle.upsert_location(
            name="Ashen Watchtower",
            location_type="dungeon",
            description="Collapsed signal tower above the pass.",
            set_as_current=True,
        )
        self._bundle.upsert_faction(
            name="Iron Syndicate",
            goal="Control the mountain toll roads.",
            clock_name="Toll Fortification",
            clock_progress=1,
            clock_max=4,
        )
        self._bundle.upsert_npc(
            name="Captain Brann",
            role="Toll Commander",
            location_id="ashen_watchtower",
            faction_id="iron_syndicate",
            stat_block_ref="veteran",
        )
        clock_result = self._bundle.advance_faction_clock(
            faction_id="iron_syndicate",
            delta=1,
            reason="Reinforcements arrived from the south.",
        )
        self.assertTrue(clock_result["ok"])
        self.assertFalse(clock_result["clock_completed"])
        self.assertEqual(2, clock_result["faction"]["clock_progress"])

        dossier = self._bundle.get_entity_dossier("npc", "captain_brann")
        self.assertTrue(dossier["ok"])
        self.assertEqual("Captain Brann", dossier["record"]["name"])

        self._bundle.add_secret_or_clue(
            "Brann hides smuggled silver in the well."
        )
        consumed = self._bundle.consume_secret_or_clue("smuggled silver")
        self.assertTrue(consumed["ok"])
        self.assertEqual(0, consumed["remaining_pool_size"])

        pc_res = self._bundle.upsert_party_member(
            name="PC 1", character_class="Fighter", level=4
        )
        self.assertTrue(pc_res["ok"])
        self.assertEqual(4, pc_res["party_member"]["level"])

        search = self._bundle.search_campaign_lore("Brann Toll")
        self.assertEqual(1, search["match_count"])
        self.assertIn("Captain Brann", search["matches"][0])

        audit = self._bundle.audit_campaign_continuity()
        self.assertEqual([], audit["issues"])

    def test_srd_lookup_validation_and_mechanics_tools(self):
        found = self._bundle.lookup_srd_monster("Bandit Captain")
        self.assertTrue(found["found"])
        self.assertEqual("2", found["monster"]["challenge_rating"])

        missing = self._bundle.lookup_srd_monster("Not A Real Monster")
        self.assertFalse(missing["found"])

        validated = self._bundle.validate_custom_monster(
            name="Ash Sentinel",
            challenge_rating="3",
            armor_class=15,
            hit_points=105,
            attack_bonus=5,
            damage_per_round=24,
        )
        self.assertTrue(validated["ok"])
        self.assertTrue(validated["in_band"])

        dcs = self._bundle.get_skill_dc_guidance()
        self.assertEqual(15, dcs["standard_dcs"]["medium"])

        roll = self._bundle.roll_dice("2d6+3")
        self.assertTrue(roll["ok"])
        self.assertGreaterEqual(roll["total"], 5)
        self.assertLessEqual(roll["total"], 15)

    def test_every_exposed_tool_documents_all_parameters(self):
        for tool_fn in self._bundle.all_tools():
            doc = inspect.getdoc(tool_fn) or ""
            sig = inspect.signature(tool_fn)
            params = [p for p in sig.parameters if p != "self"]
            with self.subTest(tool=tool_fn.__name__):
                self.assertIn("Returns:", doc)
                if params:
                    self.assertIn("Args:", doc)
                for param in params:
                    self.assertIn(f"{param}:", doc)

    def test_semantic_search_memory_tool_returns_ranked_hits(self):
        self._bundle.upsert_faction(
            name="Iron Syndicate",
            goal="Control the mountain toll roads and silver mines.",
            clock_name="Toll Fortification",
            clock_progress=2,
            clock_max=6,
        )
        res = self._bundle.semantic_search_memory("mountain toll roads silver")
        self.assertTrue(res["ok"])
        self.assertGreaterEqual(res["hit_count"], 1)
        self.assertEqual("faction:iron_syndicate", res["hits"][0]["doc_id"])


if __name__ == "__main__":
    unittest.main()
