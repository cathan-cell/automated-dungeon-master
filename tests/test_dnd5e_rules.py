"""Unit tests for deterministic D&D 5e rules and SRD 5.1 catalog."""

from __future__ import annotations

import unittest

from automated_dungeon_master import campaign_models
from automated_dungeon_master import dnd5e_rules


class Dnd5eRulesTest(unittest.TestCase):

    def test_cr_conversions(self):
        cases = (
            ("0", 10, 0.0),
            ("1/8", 25, 0.125),
            ("1/4", 50, 0.25),
            ("1/2", 100, 0.5),
            ("5", 1800, 5.0),
            ("17", 18000, 17.0),
        )
        for cr, expected_xp, expected_float in cases:
            with self.subTest(cr=cr):
                self.assertEqual(expected_xp, dnd5e_rules.cr_to_xp(cr))
                self.assertAlmostEqual(expected_float, dnd5e_rules.parse_cr(cr))

    def test_invalid_cr_raises(self):
        with self.assertRaisesRegex(ValueError, "Unsupported D&D 5e CR"):
            dnd5e_rules.cr_to_xp("3/4")

    def test_encounter_multiplier(self):
        cases = (
            (1, 4, 1.0),
            (2, 4, 1.5),
            (5, 4, 2.0),
            (2, 2, 2.0),
            (1, 6, 0.5),
            (18, 2, 5.0),
        )
        for monsters, party_size, expected in cases:
            with self.subTest(monsters=monsters, party_size=party_size):
                self.assertEqual(
                    expected,
                    dnd5e_rules.encounter_multiplier(monsters, party_size),
                )

    def test_calculate_party_thresholds_level_three_quartet(self):
        thresholds = dnd5e_rules.calculate_party_thresholds([3, 3, 3, 3])
        self.assertEqual(300, thresholds["easy"])
        self.assertEqual(600, thresholds["medium"])
        self.assertEqual(900, thresholds["hard"])
        self.assertEqual(1600, thresholds["deadly"])
        self.assertEqual(4800, thresholds["daily_budget"])

    def test_evaluate_encounter_srd_goblin_bugbear_ambush(self):
        evaluation = dnd5e_rules.evaluate_encounter(
            [3, 3, 3, 3],
            [
                {"monster_id": "goblin", "count": 4},
                {"monster_id": "bugbear", "count": 1},
            ],
        )
        self.assertEqual(5, evaluation.total_monster_count)
        self.assertEqual(400, evaluation.raw_xp)
        self.assertEqual(100, evaluation.xp_per_pc)
        self.assertEqual(2.0, evaluation.multiplier)
        self.assertEqual(800, evaluation.adjusted_xp)
        self.assertEqual(
            campaign_models.EncounterDifficulty.MEDIUM, evaluation.difficulty
        )
        self.assertEqual([], evaluation.warnings)

    def test_evaluate_encounter_warns_on_solo_high_cr_boss(self):
        evaluation = dnd5e_rules.evaluate_encounter(
            [3, 3, 3, 3],
            [{"monster_id": "young_green_dragon", "count": 1}],
        )
        self.assertEqual(
            campaign_models.EncounterDifficulty.DEADLY, evaluation.difficulty
        )
        self.assertEqual(2, len(evaluation.warnings))
        joined = " ".join(evaluation.warnings)
        self.assertIn("Spike damage risk", joined)
        self.assertIn("Solo monster", joined)

    def test_evaluate_encounter_custom_monster_with_explicit_cr(self):
        evaluation = dnd5e_rules.evaluate_encounter(
            [5, 5, 5, 5],
            [{"name": "Tidebound Reaver", "cr": "4", "count": 2}],
        )
        self.assertEqual(2200, evaluation.raw_xp)
        self.assertEqual(3300, evaluation.adjusted_xp)
        self.assertEqual(
            campaign_models.EncounterDifficulty.HARD, evaluation.difficulty
        )

    def test_validate_custom_monster_in_band_and_outlier(self):
        balanced = dnd5e_rules.validate_custom_monster(
            name="Tide Warden",
            challenge_rating="3",
            armor_class=14,
            hit_points=105,
            attack_bonus=5,
            damage_per_round=24,
        )
        self.assertTrue(balanced.in_band)
        self.assertEqual([], balanced.findings)
        self.assertEqual(700, balanced.xp)

        glass_cannon = dnd5e_rules.validate_custom_monster(
            name="Overcharged Construct",
            challenge_rating="2",
            armor_class=20,
            hit_points=25,
            attack_bonus=9,
            damage_per_round=60,
        )
        self.assertFalse(glass_cannon.in_band)
        self.assertEqual(4, len(glass_cannon.findings))

    def test_validate_custom_monster_unsupported_cr_raises(self):
        with self.assertRaisesRegex(ValueError, "supports CR 0..20"):
            dnd5e_rules.validate_custom_monster(
                name="Colossus",
                challenge_rating="30",
                armor_class=25,
                hit_points=600,
                attack_bonus=15,
                damage_per_round=150,
            )

    def test_suggest_srd_monsters_filters_by_cr_and_type(self):
        undead = dnd5e_rules.suggest_srd_monsters(
            min_cr=0.25,
            max_cr=3.0,
            creature_type="undead",
            environment="crypt",
        )
        ids = [monster.monster_id for monster in undead]
        self.assertIn("skeleton", ids)
        self.assertIn("zombie", ids)
        self.assertIn("ghoul", ids)
        self.assertIn("wight", ids)
        self.assertNotIn("wraith", ids)

    def test_roll_dice_seeded_advantage_and_disadvantage(self):
        adv = dnd5e_rules.roll_dice("1d20+5", mode="advantage", seed=42)
        disadv = dnd5e_rules.roll_dice("1d20+5", mode="disadvantage", seed=42)
        self.assertEqual(5, adv.modifier)
        self.assertGreaterEqual(adv.rolls[0], adv.discarded_rolls[0])
        self.assertLessEqual(disadv.rolls[0], disadv.discarded_rolls[0])
        self.assertEqual(adv.rolls[0] + 5, adv.total)

    def test_roll_dice_invalid_expression_raises(self):
        with self.assertRaisesRegex(ValueError, "Invalid dice expression"):
            dnd5e_rules.roll_dice("roll twenty")

    def test_generate_treasure_award_hoard_vs_individual(self):
        hoard = dnd5e_rules.generate_treasure_award("5", is_hoard=True, seed=7)
        individual = dnd5e_rules.generate_treasure_award(
            "2", is_hoard=False, seed=7
        )
        self.assertEqual("5-10", hoard.tier)
        self.assertTrue(hoard.is_hoard)
        self.assertTrue(hoard.valuables)
        self.assertTrue(hoard.magic_item_guidance)
        self.assertIn("gp", hoard.coins)

        self.assertEqual("0-4", individual.tier)
        self.assertFalse(individual.is_hoard)
        self.assertEqual([], individual.magic_item_guidance)


if __name__ == "__main__":
    unittest.main()
