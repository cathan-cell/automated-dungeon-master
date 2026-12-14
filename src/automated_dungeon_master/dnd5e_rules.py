"""Deterministic 5e-compatible (SRD 5.1) rules, math, and monster catalog.

Includes monster stat references taken from the System Reference Document 5.1
(SRD 5.1) licensed under CC-BY-4.0. See NOTICE for full attribution.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import random
import re
from types import MappingProxyType

import pydantic

from automated_dungeon_master import campaign_models

_DICE_EXPRESSION_PATTERN = re.compile(
    r"^\s*(\d*)d(\d+)\s*([+-]\s*\d+)?\s*$",
    re.IGNORECASE,
)

# Per-character-level encounter XP thresholds: (easy, medium, hard, deadly).
XP_THRESHOLDS_BY_LEVEL: Mapping[int, tuple[int, int, int, int]] = MappingProxyType(
    {
        1: (25, 50, 75, 100),
        2: (50, 100, 150, 200),
        3: (75, 150, 225, 400),
        4: (125, 250, 375, 500),
        5: (250, 500, 750, 1100),
        6: (300, 600, 900, 1400),
        7: (350, 750, 1100, 1700),
        8: (450, 900, 1400, 2100),
        9: (550, 1100, 1600, 2400),
        10: (600, 1200, 1900, 2800),
        11: (800, 1600, 2400, 3600),
        12: (1000, 2000, 3000, 4500),
        13: (1100, 2200, 3400, 5100),
        14: (1250, 2500, 3800, 5700),
        15: (1400, 2800, 4300, 6400),
        16: (1600, 3200, 4800, 7200),
        17: (2000, 3900, 5900, 8800),
        18: (2100, 4200, 6300, 9500),
        19: (2400, 4900, 7300, 10900),
        20: (2800, 5700, 8500, 12700),
    }
)

# Adventuring day XP budget per character level.
ADVENTURING_DAY_XP_BY_LEVEL: Mapping[int, int] = MappingProxyType(
    {
        1: 300,
        2: 600,
        3: 1200,
        4: 1700,
        5: 3500,
        6: 4000,
        7: 5000,
        8: 6000,
        9: 7500,
        10: 9000,
        11: 10500,
        12: 11500,
        13: 13500,
        14: 15000,
        15: 18000,
        16: 20000,
        17: 25000,
        18: 27000,
        19: 30000,
        20: 40000,
    }
)

# Challenge Rating (CR) to XP lookup table (SRD 5.1).
CR_TO_XP: Mapping[str, int] = MappingProxyType(
    {
        "0": 10,
        "1/8": 25,
        "1/4": 50,
        "1/2": 100,
        "1": 200,
        "2": 450,
        "3": 700,
        "4": 1100,
        "5": 1800,
        "6": 2300,
        "7": 2900,
        "8": 3900,
        "9": 5000,
        "10": 5900,
        "11": 7200,
        "12": 8400,
        "13": 10000,
        "14": 11500,
        "15": 13000,
        "16": 15000,
        "17": 18000,
        "18": 20000,
        "19": 22000,
        "20": 25000,
        "21": 33000,
        "22": 41000,
        "23": 50000,
        "24": 62000,
        "25": 75000,
        "26": 90000,
        "27": 105000,
        "28": 120000,
        "29": 135000,
        "30": 155000,
    }
)

# Encounter multipliers ordered so small (<3) and large (>=6) parties shift
# cleanly by one index step.
_ENCOUNTER_MULTIPLIER_LADDER: tuple[float, ...] = (
    0.5,
    1.0,
    1.5,
    2.0,
    2.5,
    3.0,
    4.0,
    5.0,
)

# Standard 5e skill check Difficulty Classes (SRD 5.1).
STANDARD_SKILL_DCS: Mapping[str, int] = MappingProxyType(
    {
        "very_easy": 5,
        "easy": 10,
        "medium": 15,
        "hard": 20,
        "very_hard": 25,
        "nearly_impossible": 30,
    }
)


class MonsterStatBlock(pydantic.BaseModel):
    """Compact SRD 5.1 monster stat reference for deterministic encounter design."""

    model_config = pydantic.ConfigDict(frozen=True)

    monster_id: str
    name: str
    size: str
    creature_type: str
    alignment: str
    armor_class: int
    hit_points: int
    hit_dice: str
    speed: str
    challenge_rating: str
    xp: int
    environments: tuple[str, ...]
    role: str
    signature_traits: tuple[str, ...] = ()
    signature_actions: tuple[str, ...] = ()


def _build_srd_monsters() -> Mapping[str, MonsterStatBlock]:
    """Builds the curated immutable SRD 5.1 monster catalog."""
    entries = (
        MonsterStatBlock(
            monster_id="commoner",
            name="Commoner",
            size="Medium",
            creature_type="humanoid",
            alignment="any alignment",
            armor_class=10,
            hit_points=4,
            hit_dice="1d8",
            speed="30 ft.",
            challenge_rating="0",
            xp=10,
            environments=("urban", "settlement", "rural"),
            role="npc",
            signature_actions=("Club: +2 to hit, 1d4 bludgeoning",),
        ),
        MonsterStatBlock(
            monster_id="bandit",
            name="Bandit",
            size="Medium",
            creature_type="humanoid",
            alignment="any non-lawful alignment",
            armor_class=12,
            hit_points=11,
            hit_dice="2d8+2",
            speed="30 ft.",
            challenge_rating="1/8",
            xp=25,
            environments=("urban", "forest", "road", "coastal"),
            role="skirmisher",
            signature_actions=(
                "Scimitar: +3 to hit, 1d6+1 slashing",
                "Light Crossbow: +3 to hit, 80/320 ft., 1d8+1 piercing",
            ),
        ),
        MonsterStatBlock(
            monster_id="cultist",
            name="Cultist",
            size="Medium",
            creature_type="humanoid",
            alignment="any non-good alignment",
            armor_class=12,
            hit_points=9,
            hit_dice="2d8",
            speed="30 ft.",
            challenge_rating="1/8",
            xp=25,
            environments=("urban", "dungeon", "ruins"),
            role="minion",
            signature_traits=("Dark Devotion: advantage vs. charmed/frightened",),
            signature_actions=("Scimitar: +3 to hit, 1d6+1 slashing",),
        ),
        MonsterStatBlock(
            monster_id="guard",
            name="Guard",
            size="Medium",
            creature_type="humanoid",
            alignment="any alignment",
            armor_class=16,
            hit_points=11,
            hit_dice="2d8+2",
            speed="30 ft.",
            challenge_rating="1/8",
            xp=25,
            environments=("urban", "settlement", "fortress"),
            role="bruiser",
            signature_actions=("Spear: +3 to hit, 1d6+1 (1d8+1 two-handed)",),
        ),
        MonsterStatBlock(
            monster_id="kobold",
            name="Kobold",
            size="Small",
            creature_type="humanoid",
            alignment="lawful evil",
            armor_class=12,
            hit_points=5,
            hit_dice="2d6-2",
            speed="30 ft.",
            challenge_rating="1/8",
            xp=25,
            environments=("dungeon", "underdark", "mountain"),
            role="minion",
            signature_traits=(
                "Pack Tactics: advantage when ally within 5 ft. of target",
                "Sunlight Sensitivity",
            ),
            signature_actions=(
                "Dagger: +4 to hit, 1d4+2 piercing",
                "Sling: +4 to hit, 30/120 ft., 1d4+2 bludgeoning",
            ),
        ),
        MonsterStatBlock(
            monster_id="acolyte",
            name="Acolyte",
            size="Medium",
            creature_type="humanoid",
            alignment="any alignment",
            armor_class=10,
            hit_points=9,
            hit_dice="2d8",
            speed="30 ft.",
            challenge_rating="1/4",
            xp=50,
            environments=("urban", "settlement", "temple"),
            role="caster",
            signature_traits=(
                "1st-level Cleric Spellcasting (Bless, Cure Wounds)",
            ),
            signature_actions=("Club: +2 to hit, 1d4 bludgeoning",),
        ),
        MonsterStatBlock(
            monster_id="goblin",
            name="Goblin",
            size="Small",
            creature_type="humanoid",
            alignment="neutral evil",
            armor_class=15,
            hit_points=7,
            hit_dice="2d6",
            speed="30 ft.",
            challenge_rating="1/4",
            xp=50,
            environments=("forest", "hills", "dungeon", "road"),
            role="skirmisher",
            signature_traits=(
                "Nimble Escape: Disengage or Hide as bonus action",
            ),
            signature_actions=(
                "Scimitar: +4 to hit, 1d6+2 slashing",
                "Shortbow: +4 to hit, 80/320 ft., 1d6+2 piercing",
            ),
        ),
        MonsterStatBlock(
            monster_id="skeleton",
            name="Skeleton",
            size="Medium",
            creature_type="undead",
            alignment="lawful evil",
            armor_class=13,
            hit_points=13,
            hit_dice="2d8+4",
            speed="30 ft.",
            challenge_rating="1/4",
            xp=50,
            environments=("dungeon", "crypt", "ruins"),
            role="artillery",
            signature_traits=(
                "Vulnerable to bludgeoning; immune to poison/exhaustion",
            ),
            signature_actions=(
                "Shortsword: +4 to hit, 1d6+2 piercing",
                "Shortbow: +4 to hit, 80/320 ft., 1d6+2 piercing",
            ),
        ),
        MonsterStatBlock(
            monster_id="wolf",
            name="Wolf",
            size="Medium",
            creature_type="beast",
            alignment="unaligned",
            armor_class=13,
            hit_points=11,
            hit_dice="2d8+2",
            speed="40 ft.",
            challenge_rating="1/4",
            xp=50,
            environments=("forest", "grassland", "hills", "road"),
            role="skirmisher",
            signature_traits=(
                "Keen Hearing and Smell",
                "Pack Tactics: advantage when ally within 5 ft.",
            ),
            signature_actions=(
                "Bite: +4 to hit, 2d4+2 piercing, DC 11 Str or knocked prone",
            ),
        ),
        MonsterStatBlock(
            monster_id="zombie",
            name="Zombie",
            size="Medium",
            creature_type="undead",
            alignment="neutral evil",
            armor_class=8,
            hit_points=22,
            hit_dice="3d8+9",
            speed="20 ft.",
            challenge_rating="1/4",
            xp=50,
            environments=("dungeon", "crypt", "swamp", "ruins"),
            role="bruiser",
            signature_traits=(
                "Undead Fortitude: Con save DC 5 + dmg to drop to 1 HP",
            ),
            signature_actions=("Slam: +3 to hit, 1d6+1 bludgeoning",),
        ),
        MonsterStatBlock(
            monster_id="hobgoblin",
            name="Hobgoblin",
            size="Medium",
            creature_type="humanoid",
            alignment="lawful evil",
            armor_class=18,
            hit_points=11,
            hit_dice="2d8+2",
            speed="30 ft.",
            challenge_rating="1/2",
            xp=100,
            environments=("hills", "fortress", "dungeon", "road"),
            role="bruiser",
            signature_traits=(
                "Martial Advantage: +2d6 damage once/turn with nearby ally",
            ),
            signature_actions=(
                "Longsword: +3 to hit, 1d8+1 slashing",
                "Longbow: +3 to hit, 150/600 ft., 1d8+1 piercing",
            ),
        ),
        MonsterStatBlock(
            monster_id="orc",
            name="Orc",
            size="Medium",
            creature_type="humanoid",
            alignment="chaotic evil",
            armor_class=13,
            hit_points=15,
            hit_dice="2d8+6",
            speed="30 ft.",
            challenge_rating="1/2",
            xp=100,
            environments=("hills", "mountain", "forest", "dungeon"),
            role="bruiser",
            signature_traits=(
                "Aggressive: bonus action move up to speed toward a hostile",
            ),
            signature_actions=(
                "Greataxe: +5 to hit, 1d12+3 slashing",
                "Javelin: +5 to hit, 30/120 ft., 1d6+3 piercing",
            ),
        ),
        MonsterStatBlock(
            monster_id="scout",
            name="Scout",
            size="Medium",
            creature_type="humanoid",
            alignment="any alignment",
            armor_class=13,
            hit_points=16,
            hit_dice="3d8+3",
            speed="30 ft.",
            challenge_rating="1/2",
            xp=100,
            environments=("forest", "hills", "road", "mountain"),
            role="artillery",
            signature_traits=("Keen Hearing and Sight",),
            signature_actions=(
                "Multiattack: two melee or two ranged attacks",
                "Longbow: +4 to hit, 150/600 ft., 1d8+2 piercing",
            ),
        ),
        MonsterStatBlock(
            monster_id="thug",
            name="Thug",
            size="Medium",
            creature_type="humanoid",
            alignment="any non-good alignment",
            armor_class=11,
            hit_points=32,
            hit_dice="5d8+10",
            speed="30 ft.",
            challenge_rating="1/2",
            xp=100,
            environments=("urban", "settlement", "coastal"),
            role="bruiser",
            signature_traits=("Pack Tactics",),
            signature_actions=(
                "Multiattack: two Mace attacks (+4 to hit, 1d6+2 bludgeoning)",
            ),
        ),
        MonsterStatBlock(
            monster_id="bugbear",
            name="Bugbear",
            size="Medium",
            creature_type="humanoid",
            alignment="chaotic evil",
            armor_class=16,
            hit_points=27,
            hit_dice="5d8+5",
            speed="30 ft.",
            challenge_rating="1",
            xp=200,
            environments=("dungeon", "forest", "hills"),
            role="bruiser",
            signature_traits=(
                "Brute: extra weapon die on melee hits",
                "Surprise Attack: +2d6 damage in round 1 vs. surprised target",
            ),
            signature_actions=("Morningstar: +4 to hit, 2d8+2 piercing",),
        ),
        MonsterStatBlock(
            monster_id="dire_wolf",
            name="Dire Wolf",
            size="Large",
            creature_type="beast",
            alignment="unaligned",
            armor_class=14,
            hit_points=37,
            hit_dice="5d10+10",
            speed="50 ft.",
            challenge_rating="1",
            xp=200,
            environments=("forest", "hills", "arctic"),
            role="bruiser",
            signature_traits=("Keen Hearing and Smell", "Pack Tactics"),
            signature_actions=(
                "Bite: +5 to hit, 2d6+3 piercing, DC 13 Str or knocked prone",
            ),
        ),
        MonsterStatBlock(
            monster_id="ghoul",
            name="Ghoul",
            size="Medium",
            creature_type="undead",
            alignment="chaotic evil",
            armor_class=12,
            hit_points=22,
            hit_dice="5d8",
            speed="30 ft.",
            challenge_rating="1",
            xp=200,
            environments=("crypt", "dungeon", "ruins", "swamp"),
            role="controller",
            signature_actions=(
                "Bite: +2 to hit, 2d6+2 piercing",
                "Claws: +4 to hit, 2d4+2 slashing, DC 10 Con or paralyzed 1 min",
            ),
        ),
        MonsterStatBlock(
            monster_id="giant_spider",
            name="Giant Spider",
            size="Large",
            creature_type="beast",
            alignment="unaligned",
            armor_class=14,
            hit_points=26,
            hit_dice="4d10+4",
            speed="30 ft., climb 30 ft.",
            challenge_rating="1",
            xp=200,
            environments=("forest", "dungeon", "underdark", "ruins"),
            role="controller",
            signature_traits=("Spider Climb", "Web Sense", "Web Walker"),
            signature_actions=(
                "Bite: +5 to hit, 1d8+3 piercing + 2d8 poison (DC 11 Con half)",
                "Web (Recharge 5-6): +5 to hit, restrained (DC 12 Str)",
            ),
        ),
        MonsterStatBlock(
            monster_id="spy",
            name="Spy",
            size="Medium",
            creature_type="humanoid",
            alignment="any alignment",
            armor_class=12,
            hit_points=27,
            hit_dice="6d8",
            speed="30 ft.",
            challenge_rating="1",
            xp=200,
            environments=("urban", "settlement"),
            role="skirmisher",
            signature_traits=(
                "Cunning Action",
                "Sneak Attack (+2d6 once/turn)",
            ),
            signature_actions=(
                "Multiattack: two Shortsword attacks (+4 to hit, 1d6+2)",
            ),
        ),
        MonsterStatBlock(
            monster_id="bandit_captain",
            name="Bandit Captain",
            size="Medium",
            creature_type="humanoid",
            alignment="any non-lawful alignment",
            armor_class=15,
            hit_points=65,
            hit_dice="10d8+20",
            speed="30 ft.",
            challenge_rating="2",
            xp=450,
            environments=("urban", "road", "coastal", "forest"),
            role="boss",
            signature_traits=("Parry reaction: +2 AC against one melee attack",),
            signature_actions=(
                "Multiattack: 2 Scimitar (+5, 1d6+3) + 1 Dagger (+5, 1d4+3)",
            ),
        ),
        MonsterStatBlock(
            monster_id="cult_fanatic",
            name="Cult Fanatic",
            size="Medium",
            creature_type="humanoid",
            alignment="any non-good alignment",
            armor_class=13,
            hit_points=33,
            hit_dice="6d8+6",
            speed="30 ft.",
            challenge_rating="2",
            xp=450,
            environments=("urban", "dungeon", "ruins", "temple"),
            role="caster",
            signature_traits=(
                "Dark Devotion",
                "4th-level Spellcasting (Hold Person, Spiritual Weapon, Inflict)",
            ),
            signature_actions=(
                "Multiattack: two Dagger attacks (+4 to hit, 1d4+2)",
            ),
        ),
        MonsterStatBlock(
            monster_id="gargoyle",
            name="Gargoyle",
            size="Medium",
            creature_type="elemental",
            alignment="chaotic evil",
            armor_class=15,
            hit_points=52,
            hit_dice="7d8+21",
            speed="30 ft., fly 60 ft.",
            challenge_rating="2",
            xp=450,
            environments=("ruins", "dungeon", "urban", "mountain"),
            role="skirmisher",
            signature_traits=(
                "False Appearance (statue)",
                "Resistant to nonmagical non-adamantine weapons",
            ),
            signature_actions=(
                "Multiattack: Bite (+4, 1d6+2) and Claws (+4, 1d6+2)",
            ),
        ),
        MonsterStatBlock(
            monster_id="gelatinous_cube",
            name="Gelatinous Cube",
            size="Large",
            creature_type="ooze",
            alignment="unaligned",
            armor_class=6,
            hit_points=84,
            hit_dice="8d10+40",
            speed="15 ft.",
            challenge_rating="2",
            xp=450,
            environments=("dungeon", "underdark"),
            role="controller",
            signature_traits=("Transparent (DC 15 Perception to spot)",),
            signature_actions=(
                "Pseudopod: +4 to hit, 3d6 acid",
                "Engulf: DC 12 Dex or restrained + 3d6 acid (6d6/turn)",
            ),
        ),
        MonsterStatBlock(
            monster_id="mimic",
            name="Mimic",
            size="Medium",
            creature_type="monstrosity",
            alignment="neutral",
            armor_class=12,
            hit_points=58,
            hit_dice="9d8+18",
            speed="15 ft.",
            challenge_rating="2",
            xp=450,
            environments=("dungeon", "ruins", "underdark"),
            role="controller",
            signature_traits=("Shapechanger", "Adhesive (auto-grapple DC 13)"),
            signature_actions=(
                "Pseudopod: +5 to hit, 1d8+3 bludgeoning",
                "Bite: +5 to hit, 1d8+3 piercing + 1d8 acid",
            ),
        ),
        MonsterStatBlock(
            monster_id="ogre",
            name="Ogre",
            size="Large",
            creature_type="giant",
            alignment="chaotic evil",
            armor_class=11,
            hit_points=59,
            hit_dice="7d10+21",
            speed="40 ft.",
            challenge_rating="2",
            xp=450,
            environments=("hills", "mountain", "swamp", "dungeon"),
            role="bruiser",
            signature_actions=(
                "Greatclub: +6 to hit, 2d8+4 bludgeoning",
                "Javelin: +6 to hit, 30/120 ft., 2d6+4 piercing",
            ),
        ),
        MonsterStatBlock(
            monster_id="priest",
            name="Priest",
            size="Medium",
            creature_type="humanoid",
            alignment="any alignment",
            armor_class=13,
            hit_points=27,
            hit_dice="5d8+5",
            speed="25 ft.",
            challenge_rating="2",
            xp=450,
            environments=("urban", "settlement", "temple"),
            role="caster",
            signature_traits=(
                "5th-level Cleric Spellcasting (Spirit Guardians, Dispel Magic)",
                "Divine Eminence (+3d6 radiant on melee hit)",
            ),
            signature_actions=("Mace: +2 to hit, 1d6 bludgeoning",),
        ),
        MonsterStatBlock(
            monster_id="basilisk",
            name="Basilisk",
            size="Medium",
            creature_type="monstrosity",
            alignment="unaligned",
            armor_class=15,
            hit_points=52,
            hit_dice="8d8+16",
            speed="20 ft.",
            challenge_rating="3",
            xp=700,
            environments=("mountain", "underdark", "ruins"),
            role="controller",
            signature_traits=(
                "Petrifying Gaze: DC 12 Con or restrained -> petrified",
            ),
            signature_actions=("Bite: +5 to hit, 2d6+3 piercing + 2d6 poison",),
        ),
        MonsterStatBlock(
            monster_id="knight",
            name="Knight",
            size="Medium",
            creature_type="humanoid",
            alignment="any alignment",
            armor_class=18,
            hit_points=52,
            hit_dice="8d8+16",
            speed="30 ft.",
            challenge_rating="3",
            xp=700,
            environments=("urban", "settlement", "fortress"),
            role="bruiser",
            signature_traits=("Brave", "Parry reaction (+2 AC)"),
            signature_actions=(
                "Multiattack: two Greatsword attacks (+5 to hit, 2d6+3)",
                "Leadership (Recharges Short Rest): allies add 1d4 to attacks",
            ),
        ),
        MonsterStatBlock(
            monster_id="owlbear",
            name="Owlbear",
            size="Large",
            creature_type="monstrosity",
            alignment="unaligned",
            armor_class=13,
            hit_points=59,
            hit_dice="7d10+21",
            speed="40 ft.",
            challenge_rating="3",
            xp=700,
            environments=("forest", "hills"),
            role="bruiser",
            signature_traits=("Keen Sight and Smell",),
            signature_actions=(
                "Multiattack: Beak (+7, 1d10+5) and Claws (+7, 2d8+5)",
            ),
        ),
        MonsterStatBlock(
            monster_id="veteran",
            name="Veteran",
            size="Medium",
            creature_type="humanoid",
            alignment="any alignment",
            armor_class=17,
            hit_points=58,
            hit_dice="9d8+18",
            speed="30 ft.",
            challenge_rating="3",
            xp=700,
            environments=("urban", "fortress", "road", "settlement"),
            role="bruiser",
            signature_actions=(
                "Multiattack: 2 Longsword (+5, 1d8+3) + 1 Shortsword (+5, 1d6+3)",
            ),
        ),
        MonsterStatBlock(
            monster_id="wight",
            name="Wight",
            size="Medium",
            creature_type="undead",
            alignment="neutral evil",
            armor_class=14,
            hit_points=45,
            hit_dice="6d8+18",
            speed="30 ft.",
            challenge_rating="3",
            xp=700,
            environments=("crypt", "dungeon", "ruins"),
            role="boss",
            signature_traits=(
                "Sunlight Sensitivity",
                "Resistant to necrotic & nonmagical non-silvered weapons",
            ),
            signature_actions=(
                "Multiattack: 2 Longsword or Longbow attacks",
                "Life Drain: +4 to hit, 1d6+2 necrotic, DC 13 Con or max HP cut",
            ),
        ),
        MonsterStatBlock(
            monster_id="ettin",
            name="Ettin",
            size="Large",
            creature_type="giant",
            alignment="chaotic evil",
            armor_class=12,
            hit_points=85,
            hit_dice="10d10+30",
            speed="40 ft.",
            challenge_rating="4",
            xp=1100,
            environments=("hills", "mountain", "underdark"),
            role="bruiser",
            signature_traits=(
                "Two Heads: advantage on Perception & mental saves",
            ),
            signature_actions=(
                "Multiattack: Battleaxe (+7, 2d8+5) and Morningstar (+7, 2d8+5)",
            ),
        ),
        MonsterStatBlock(
            monster_id="ghost",
            name="Ghost",
            size="Medium",
            creature_type="undead",
            alignment="any alignment",
            armor_class=11,
            hit_points=45,
            hit_dice="10d8",
            speed="0 ft., fly 40 ft. (hover)",
            challenge_rating="4",
            xp=1100,
            environments=("crypt", "ruins", "dungeon", "urban"),
            role="controller",
            signature_traits=("Incorporeal Movement", "Ethereal Sight"),
            signature_actions=(
                "Withering Touch: +5 to hit, 4d6+3 necrotic",
                "Possession (Recharge 6): DC 13 Cha save",
            ),
        ),
        MonsterStatBlock(
            monster_id="fire_elemental",
            name="Fire Elemental",
            size="Large",
            creature_type="elemental",
            alignment="neutral",
            armor_class=13,
            hit_points=102,
            hit_dice="12d10+36",
            speed="50 ft.",
            challenge_rating="5",
            xp=1800,
            environments=("dungeon", "planar", "mountain"),
            role="skirmisher",
            signature_traits=("Fire Form: ignites foes on contact (1d10 fire)",),
            signature_actions=(
                "Multiattack: two Touch attacks (+6 to hit, 2d6+3 fire)",
            ),
        ),
        MonsterStatBlock(
            monster_id="gladiator",
            name="Gladiator",
            size="Medium",
            creature_type="humanoid",
            alignment="any alignment",
            armor_class=16,
            hit_points=112,
            hit_dice="15d8+45",
            speed="30 ft.",
            challenge_rating="5",
            xp=1800,
            environments=("urban", "fortress", "settlement"),
            role="boss",
            signature_traits=("Brute (+1 weapon die)", "Parry (+3 AC reaction)"),
            signature_actions=(
                "Multiattack: 3 Spear attacks (+7, 2d6+4) or Shield Bash (DC 15)",
            ),
        ),
        MonsterStatBlock(
            monster_id="hill_giant",
            name="Hill Giant",
            size="Huge",
            creature_type="giant",
            alignment="chaotic evil",
            armor_class=13,
            hit_points=105,
            hit_dice="10d12+40",
            speed="40 ft.",
            challenge_rating="5",
            xp=1800,
            environments=("hills", "mountain", "road"),
            role="bruiser",
            signature_actions=(
                "Multiattack: two Greatclub attacks (+8 to hit, 3d8+5)",
                "Rock: +8 to hit, 60/240 ft., 3d10+5 bludgeoning",
            ),
        ),
        MonsterStatBlock(
            monster_id="troll",
            name="Troll",
            size="Large",
            creature_type="giant",
            alignment="chaotic evil",
            armor_class=15,
            hit_points=84,
            hit_dice="8d10+40",
            speed="30 ft.",
            challenge_rating="5",
            xp=1800,
            environments=("swamp", "hills", "forest", "underdark"),
            role="bruiser",
            signature_traits=(
                "Regeneration: +10 HP/turn unless damaged by acid or fire",
            ),
            signature_actions=(
                "Multiattack: Bite (+7, 1d6+4) and 2 Claws (+7, 2d6+4)",
            ),
        ),
        MonsterStatBlock(
            monster_id="vampire_spawn",
            name="Vampire Spawn",
            size="Medium",
            creature_type="undead",
            alignment="neutral evil",
            armor_class=15,
            hit_points=82,
            hit_dice="11d8+33",
            speed="30 ft.",
            challenge_rating="5",
            xp=1800,
            environments=("crypt", "urban", "ruins", "dungeon"),
            role="skirmisher",
            signature_traits=("Regeneration (+10 HP/turn)", "Spider Climb"),
            signature_actions=(
                "Multiattack: 2 Claws (+6, 2d4+3 or grapple) or Claw + Bite",
                "Bite: +6, 1d6+3 piercing + 2d6 necrotic (max HP reduction)",
            ),
        ),
        MonsterStatBlock(
            monster_id="wraith",
            name="Wraith",
            size="Medium",
            creature_type="undead",
            alignment="neutral evil",
            armor_class=13,
            hit_points=67,
            hit_dice="9d8+27",
            speed="0 ft., fly 60 ft. (hover)",
            challenge_rating="5",
            xp=1800,
            environments=("crypt", "dungeon", "ruins"),
            role="controller",
            signature_traits=("Incorporeal Movement", "Sunlight Sensitivity"),
            signature_actions=(
                "Life Drain: +6 to hit, 4d8+3 necrotic (DC 14 Con max HP cut)",
                "Create Specter from humanoid corpse",
            ),
        ),
        MonsterStatBlock(
            monster_id="mage",
            name="Mage",
            size="Medium",
            creature_type="humanoid",
            alignment="any alignment",
            armor_class=12,
            hit_points=40,
            hit_dice="9d8",
            speed="30 ft.",
            challenge_rating="6",
            xp=2300,
            environments=("urban", "fortress", "dungeon", "settlement"),
            role="caster",
            signature_traits=(
                "9th-level Wizard Spellcasting (Counterspell, Fireball, Cone of Cold)",
            ),
            signature_actions=("Dagger: +5 to hit, 1d4+2 piercing",),
        ),
        MonsterStatBlock(
            monster_id="stone_giant",
            name="Stone Giant",
            size="Huge",
            creature_type="giant",
            alignment="neutral",
            armor_class=17,
            hit_points=126,
            hit_dice="11d12+55",
            speed="40 ft.",
            challenge_rating="7",
            xp=2900,
            environments=("mountain", "underdark", "hills"),
            role="artillery",
            signature_traits=("Stone Camouflage", "Rock Catching reaction"),
            signature_actions=(
                "Multiattack: two Greatclub attacks (+9 to hit, 3d8+6)",
                "Rock: +9 to hit, 60/240 ft., 4d10+6 bludgeoning (DC 17 prone)",
            ),
        ),
        MonsterStatBlock(
            monster_id="assassin",
            name="Assassin",
            size="Medium",
            creature_type="humanoid",
            alignment="any non-good alignment",
            armor_class=15,
            hit_points=78,
            hit_dice="12d8+24",
            speed="30 ft.",
            challenge_rating="8",
            xp=3900,
            environments=("urban", "settlement", "fortress"),
            role="skirmisher",
            signature_traits=(
                "Assassinate: auto-crit vs. surprised targets",
                "Sneak Attack (+4d6 once/turn)",
                "Evasion",
            ),
            signature_actions=(
                "Multiattack: 2 Shortsword (+6, 1d6+3 + 7d6 poison DC 15 Con)",
            ),
        ),
        MonsterStatBlock(
            monster_id="young_green_dragon",
            name="Young Green Dragon",
            size="Large",
            creature_type="dragon",
            alignment="lawful evil",
            armor_class=18,
            hit_points=136,
            hit_dice="16d10+48",
            speed="40 ft., fly 80 ft., swim 40 ft.",
            challenge_rating="8",
            xp=3900,
            environments=("forest", "swamp", "ruins"),
            role="boss",
            signature_traits=("Amphibious",),
            signature_actions=(
                "Multiattack: Bite (+7, 2d10+4+2d6 poison) + 2 Claws (+7, 2d6+4)",
                "Poison Breath (Recharge 5-6): 30-ft. cone, DC 14 Con, 12d6",
            ),
        ),
        MonsterStatBlock(
            monster_id="fire_giant",
            name="Fire Giant",
            size="Huge",
            creature_type="giant",
            alignment="lawful evil",
            armor_class=18,
            hit_points=162,
            hit_dice="13d12+78",
            speed="30 ft.",
            challenge_rating="9",
            xp=5000,
            environments=("mountain", "fortress", "underdark"),
            role="bruiser",
            signature_traits=("Fire Immunity",),
            signature_actions=(
                "Multiattack: two Greatsword attacks (+11 to hit, 6d6+7)",
                "Rock: +11 to hit, 60/240 ft., 4d10+7 bludgeoning",
            ),
        ),
        MonsterStatBlock(
            monster_id="aboleth",
            name="Aboleth",
            size="Large",
            creature_type="aberration",
            alignment="lawful evil",
            armor_class=17,
            hit_points=135,
            hit_dice="18d10+36",
            speed="10 ft., swim 40 ft.",
            challenge_rating="10",
            xp=5900,
            environments=("underdark", "coastal", "dungeon"),
            role="boss",
            signature_traits=(
                "Probing Telepathy",
                "Mucous Cloud",
                "Legendary Actions",
            ),
            signature_actions=(
                "Multiattack: 3 Tentacle attacks (+9, 2d6+5, disease DC 14 Con)",
                "Enslave (3/Day): DC 14 Wis save or charmed",
            ),
        ),
        MonsterStatBlock(
            monster_id="young_red_dragon",
            name="Young Red Dragon",
            size="Large",
            creature_type="dragon",
            alignment="chaotic evil",
            armor_class=18,
            hit_points=178,
            hit_dice="17d10+85",
            speed="40 ft., climb 40 ft., fly 80 ft.",
            challenge_rating="10",
            xp=5900,
            environments=("mountain", "hills", "dungeon"),
            role="boss",
            signature_traits=("Fire Immunity",),
            signature_actions=(
                "Multiattack: Bite (+10, 2d10+6+1d6 fire) + 2 Claws (+10, 2d6+6)",
                "Fire Breath (Recharge 5-6): 30-ft. cone, DC 17 Dex, 16d6 fire",
            ),
        ),
        MonsterStatBlock(
            monster_id="archmage",
            name="Archmage",
            size="Medium",
            creature_type="humanoid",
            alignment="any alignment",
            armor_class=12,
            hit_points=99,
            hit_dice="18d8+18",
            speed="30 ft.",
            challenge_rating="12",
            xp=8400,
            environments=("urban", "fortress", "planar"),
            role="boss",
            signature_traits=(
                "Magic Resistance",
                "18th-level Wizard Spellcasting (Time Stop, Globe, Wall of Force)",
            ),
            signature_actions=("Dagger: +6 to hit, 1d4+2 piercing",),
        ),
        MonsterStatBlock(
            monster_id="adult_black_dragon",
            name="Adult Black Dragon",
            size="Huge",
            creature_type="dragon",
            alignment="chaotic evil",
            armor_class=19,
            hit_points=195,
            hit_dice="17d12+85",
            speed="40 ft., fly 80 ft., swim 40 ft.",
            challenge_rating="14",
            xp=11500,
            environments=("swamp", "ruins", "dungeon"),
            role="boss",
            signature_traits=(
                "Legendary Resistance (3/Day)",
                "Legendary Actions",
            ),
            signature_actions=(
                "Multiattack: Frightful Presence + Bite (+11) + 2 Claws (+11)",
                "Acid Breath (Recharge 5-6): 60-ft. line, DC 18 Dex, 12d8 acid",
            ),
        ),
        MonsterStatBlock(
            monster_id="adult_red_dragon",
            name="Adult Red Dragon",
            size="Huge",
            creature_type="dragon",
            alignment="chaotic evil",
            armor_class=19,
            hit_points=256,
            hit_dice="19d12+133",
            speed="40 ft., climb 40 ft., fly 80 ft.",
            challenge_rating="17",
            xp=18000,
            environments=("mountain", "dungeon", "planar"),
            role="boss",
            signature_traits=(
                "Legendary Resistance (3/Day)",
                "Legendary Actions",
            ),
            signature_actions=(
                "Multiattack: Frightful Presence + Bite (+14) + 2 Claws (+14)",
                "Fire Breath (Recharge 5-6): 60-ft. cone, DC 21 Dex, 18d6 fire",
            ),
        ),
    )
    return MappingProxyType({monster.monster_id: monster for monster in entries})


SRD_MONSTERS: Mapping[str, MonsterStatBlock] = _build_srd_monsters()


class EncounterMonsterSpec(pydantic.BaseModel):
    """Monster group included in an encounter budget calculation."""

    name: str = pydantic.Field(min_length=1)
    count: int = pydantic.Field(ge=1)
    challenge_rating: str
    xp_each: int = pydantic.Field(ge=0)


class EncounterEvaluation(pydantic.BaseModel):
    """Deterministic 5e combat encounter budget and difficulty analysis."""

    party_levels: list[int]
    party_thresholds: dict[str, int]
    daily_budget_xp: int
    monsters: list[EncounterMonsterSpec]
    total_monster_count: int
    raw_xp: int
    xp_per_pc: int
    multiplier: float
    adjusted_xp: int
    difficulty: campaign_models.EncounterDifficulty
    daily_budget_percent: float
    warnings: list[str] = pydantic.Field(default_factory=list)


class DiceRollResult(pydantic.BaseModel):
    """Outcome of a deterministic or seeded polyhedral dice roll."""

    expression: str
    mode: str
    rolls: list[int]
    discarded_rolls: list[int] = pydantic.Field(default_factory=list)
    modifier: int
    total: int


class TreasureAward(pydantic.BaseModel):
    """CR-appropriate 5e treasure parcel."""

    challenge_rating: str
    tier: str
    is_hoard: bool
    coins: dict[str, int]
    valuables: list[str] = pydantic.Field(default_factory=list)
    magic_item_guidance: list[str] = pydantic.Field(default_factory=list)


def parse_cr(challenge_rating: str) -> float:
    """Converts a 5e CR string ('1/8', '1/4', '1/2', '5') to a float."""
    cleaned = challenge_rating.strip()
    if cleaned not in CR_TO_XP:
        raise ValueError(f"Unsupported D&D 5e CR: {challenge_rating!r}.")
    if "/" in cleaned:
        numerator_str, denominator_str = cleaned.split("/", maxsplit=1)
        return int(numerator_str) / int(denominator_str)
    return float(int(cleaned))


def cr_to_xp(challenge_rating: str) -> int:
    """Returns the 5e XP value for a Challenge Rating."""
    cleaned = challenge_rating.strip()
    if cleaned not in CR_TO_XP:
        raise ValueError(f"Unsupported D&D 5e CR: {challenge_rating!r}.")
    return CR_TO_XP[cleaned]


def ability_modifier(score: int) -> int:
    """Computes the 5e ability modifier from a 1-30 ability score."""
    return math.floor((score - 10) / 2)


def proficiency_bonus(level_or_cr: float) -> int:
    """Computes the 5e proficiency bonus for character level or monster CR."""
    effective = max(1, math.ceil(level_or_cr))
    return 2 + (effective - 1) // 4


def calculate_party_thresholds(party_levels: Sequence[int]) -> Mapping[str, int]:
    """Computes Easy/Medium/Hard/Deadly encounter XP thresholds for a party."""
    if not party_levels:
        raise ValueError("party_levels must contain at least one character level.")
    easy = medium = hard = deadly = daily_budget = 0
    for level in party_levels:
        if level not in XP_THRESHOLDS_BY_LEVEL:
            raise ValueError(f"Character level must be 1..20, got {level}.")
        lvl_easy, lvl_medium, lvl_hard, lvl_deadly = XP_THRESHOLDS_BY_LEVEL[level]
        easy += lvl_easy
        medium += lvl_medium
        hard += lvl_hard
        deadly += lvl_deadly
        daily_budget += ADVENTURING_DAY_XP_BY_LEVEL[level]
    return MappingProxyType(
        {
            "easy": easy,
            "medium": medium,
            "hard": hard,
            "deadly": deadly,
            "daily_budget": daily_budget,
        }
    )


def encounter_multiplier(monster_count: int, party_size: int) -> float:
    """Computes the 5e encounter XP multiplier for monster count and party size."""
    if monster_count < 1:
        raise ValueError(f"monster_count must be >= 1, got {monster_count}.")
    if party_size < 1:
        raise ValueError(f"party_size must be >= 1, got {party_size}.")

    if monster_count == 1:
        tier_index = 1
    elif monster_count == 2:
        tier_index = 2
    elif monster_count <= 6:
        tier_index = 3
    elif monster_count <= 10:
        tier_index = 4
    elif monster_count <= 14:
        tier_index = 5
    else:
        tier_index = 6

    if party_size < 3:
        tier_index = min(tier_index + 1, len(_ENCOUNTER_MULTIPLIER_LADDER) - 1)
    elif party_size >= 6:
        tier_index = max(tier_index - 1, 0)

    return _ENCOUNTER_MULTIPLIER_LADDER[tier_index]


def lookup_srd_monster(query: str) -> MonsterStatBlock | None:
    """Looks up a monster in the built-in SRD 5.1 catalog by ID or name."""
    try:
        normalized = campaign_models.slugify_id(query)
    except ValueError:
        return None
    return SRD_MONSTERS.get(normalized)


def suggest_srd_monsters(
    *,
    min_cr: float = 0.0,
    max_cr: float = 30.0,
    creature_type: str = "",
    environment: str = "",
    role: str = "",
    limit: int = 10,
) -> Sequence[MonsterStatBlock]:
    """Filters the built-in SRD 5.1 catalog by CR range, type, habitat, and role."""
    type_filter = creature_type.strip().lower()
    env_filter = environment.strip().lower()
    role_filter = role.strip().lower()
    matches: list[MonsterStatBlock] = []
    for monster in SRD_MONSTERS.values():
        cr_value = parse_cr(monster.challenge_rating)
        if cr_value < min_cr or cr_value > max_cr:
            continue
        if type_filter and monster.creature_type.lower() != type_filter:
            continue
        if env_filter and env_filter not in monster.environments:
            continue
        if role_filter and monster.role.lower() != role_filter:
            continue
        matches.append(monster)
    matches.sort(key=lambda item: (parse_cr(item.challenge_rating), item.name))
    return tuple(matches[: max(1, limit)])


def evaluate_encounter(
    party_levels: Sequence[int],
    monster_specs: Sequence[Mapping[str, str | int]],
) -> EncounterEvaluation:
    """Evaluates a 5e combat encounter against party XP thresholds."""
    if not monster_specs:
        raise ValueError("monster_specs must include at least one monster group.")

    thresholds = calculate_party_thresholds(party_levels)
    resolved: list[EncounterMonsterSpec] = []
    total_count = 0
    raw_xp = 0
    max_monster_cr = 0.0

    for spec in monster_specs:
        count = int(spec.get("count", 1))
        if count < 1:
            raise ValueError(f"Monster count must be >= 1, got {count}.")
        raw_name = str(spec.get("monster_id") or spec.get("name") or "").strip()
        srd_entry = lookup_srd_monster(raw_name) if raw_name else None
        if srd_entry is not None and not spec.get("cr"):
            cr_str = srd_entry.challenge_rating
            xp_each = srd_entry.xp
            display_name = srd_entry.name
        else:
            cr_raw = spec.get("cr")
            if not cr_raw:
                raise ValueError(
                    f'Monster {raw_name!r} not in SRD catalog; provide explicit "cr".'
                )
            cr_str = str(cr_raw).strip()
            xp_each = cr_to_xp(cr_str)
            display_name = raw_name or f"CR {cr_str} Creature"

        resolved.append(
            EncounterMonsterSpec(
                name=display_name,
                count=count,
                challenge_rating=cr_str,
                xp_each=xp_each,
            )
        )
        total_count += count
        raw_xp += xp_each * count
        max_monster_cr = max(max_monster_cr, parse_cr(cr_str))

    mult = encounter_multiplier(total_count, len(party_levels))
    adjusted_xp = int(round(raw_xp * mult))

    if adjusted_xp >= thresholds["deadly"]:
        difficulty = campaign_models.EncounterDifficulty.DEADLY
    elif adjusted_xp >= thresholds["hard"]:
        difficulty = campaign_models.EncounterDifficulty.HARD
    elif adjusted_xp >= thresholds["medium"]:
        difficulty = campaign_models.EncounterDifficulty.MEDIUM
    elif adjusted_xp >= thresholds["easy"]:
        difficulty = campaign_models.EncounterDifficulty.EASY
    else:
        difficulty = campaign_models.EncounterDifficulty.TRIVIAL

    avg_level = sum(party_levels) / len(party_levels)
    warnings: list[str] = []
    if max_monster_cr >= avg_level + 3:
        warnings.append(
            f"Spike damage risk: max monster CR ({max_monster_cr:g}) exceeds "
            f"average party level ({avg_level:.1f}) by 3+."
        )
    if total_count > len(party_levels) * 2:
        warnings.append(
            f"Action-economy swarm warning: {total_count} enemies vs. "
            f"{len(party_levels)} PCs can swing rapidly."
        )
    if total_count == 1 and len(party_levels) >= 4:
        warnings.append(
            "Solo monster action-economy warning: consider lair actions, minions, "
            "or terrain hazards so the party does not focus-fire it in 1-2 rounds."
        )

    daily_budget = thresholds["daily_budget"]
    daily_percent = round((adjusted_xp / daily_budget) * 100.0, 1)

    return EncounterEvaluation(
        party_levels=list(party_levels),
        party_thresholds={
            "easy": thresholds["easy"],
            "medium": thresholds["medium"],
            "hard": thresholds["hard"],
            "deadly": thresholds["deadly"],
        },
        daily_budget_xp=daily_budget,
        monsters=resolved,
        total_monster_count=total_count,
        raw_xp=raw_xp,
        xp_per_pc=raw_xp // len(party_levels),
        multiplier=mult,
        adjusted_xp=adjusted_xp,
        difficulty=difficulty,
        daily_budget_percent=daily_percent,
        warnings=warnings,
    )


def roll_dice(
    expression: str,
    *,
    mode: str = "normal",
    seed: int | None = None,
) -> DiceRollResult:
    """Rolls polyhedral dice from standard notation like '2d6+3' or 'd20'."""
    normalized_mode = mode.strip().lower()
    if normalized_mode not in ("normal", "advantage", "disadvantage"):
        raise ValueError(
            f"mode must be normal, advantage, or disadvantage; got {mode!r}."
        )

    match = _DICE_EXPRESSION_PATTERN.match(expression)
    if match is None:
        raise ValueError(f"Invalid dice expression: {expression!r}.")

    count_str, sides_str, mod_str = match.groups()
    num_dice = int(count_str) if count_str else 1
    num_sides = int(sides_str)
    modifier = int(mod_str.replace(" ", "")) if mod_str else 0

    if num_dice < 1 or num_dice > 100:
        raise ValueError(f"Number of dice must be 1..100, got {num_dice}.")
    if num_sides < 2 or num_sides > 1000:
        raise ValueError(f"Die sides must be 2..1000, got {num_sides}.")

    rng = random.Random(seed)
    first_rolls = [rng.randint(1, num_sides) for _ in range(num_dice)]

    if normalized_mode == "normal":
        return DiceRollResult(
            expression=expression.strip(),
            mode=normalized_mode,
            rolls=first_rolls,
            modifier=modifier,
            total=sum(first_rolls) + modifier,
        )

    second_rolls = [rng.randint(1, num_sides) for _ in range(num_dice)]
    first_sum = sum(first_rolls)
    second_sum = sum(second_rolls)
    pick_first = (
        first_sum >= second_sum
        if normalized_mode == "advantage"
        else first_sum <= second_sum
    )
    kept, discarded = (
        (first_rolls, second_rolls) if pick_first else (second_rolls, first_rolls)
    )
    return DiceRollResult(
        expression=expression.strip(),
        mode=normalized_mode,
        rolls=kept,
        discarded_rolls=discarded,
        modifier=modifier,
        total=sum(kept) + modifier,
    )


def _sum_dice(rng: random.Random, num_dice: int, sides: int) -> int:
    """Rolls num_dice d(sides) using rng and returns the sum."""
    return sum(rng.randint(1, sides) for _ in range(num_dice))


def generate_treasure_award(
    challenge_rating: str,
    *,
    is_hoard: bool = False,
    seed: int | None = None,
) -> TreasureAward:
    """Generates a CR-tier appropriate 5e treasure parcel."""
    cr_value = parse_cr(challenge_rating)
    rng = random.Random(seed)
    coins: dict[str, int] = {}
    valuables: list[str] = []
    magic_guidance: list[str] = []

    if cr_value <= 4:
        tier = "0-4"
        if is_hoard:
            coins = {
                "cp": _sum_dice(rng, 6, 6) * 100,
                "sp": _sum_dice(rng, 3, 6) * 100,
                "gp": _sum_dice(rng, 2, 6) * 10,
            }
            valuables = [f"{_sum_dice(rng, 2, 6)}x 10 gp gemstones (quartz/agate)"]
            magic_guidance = [
                "1-2 consumables (e.g. Potion of Healing, 1st-level Spell Scroll) "
                "or 1 Common/Uncommon utility item."
            ]
        else:
            coins = {"sp": _sum_dice(rng, 4, 6), "gp": _sum_dice(rng, 2, 6)}
    elif cr_value <= 10:
        tier = "5-10"
        if is_hoard:
            coins = {
                "cp": _sum_dice(rng, 2, 6) * 100,
                "sp": _sum_dice(rng, 2, 6) * 1000,
                "gp": _sum_dice(rng, 6, 6) * 100,
                "pp": _sum_dice(rng, 3, 6) * 10,
            }
            valuables = [f"{_sum_dice(rng, 2, 4)}x 250 gp art objects"]
            magic_guidance = [
                "Uncommon consumables plus 1 Uncommon or Rare permanent magic item."
            ]
        else:
            coins = {"gp": _sum_dice(rng, 4, 6) * 10}
    elif cr_value <= 16:
        tier = "11-16"
        if is_hoard:
            coins = {
                "gp": _sum_dice(rng, 4, 6) * 1000,
                "pp": _sum_dice(rng, 5, 6) * 100,
            }
            valuables = [
                f"{_sum_dice(rng, 2, 4)}x 750 gp art objects or 500 gp gems"
            ]
            magic_guidance = [
                "1-2 Rare or Very Rare permanent items plus 1d4 high-tier potions or scrolls."
            ]
        else:
            coins = {
                "gp": _sum_dice(rng, 2, 6) * 100,
                "pp": _sum_dice(rng, 2, 6) * 10,
            }
    else:
        tier = "17+"
        if is_hoard:
            coins = {
                "gp": _sum_dice(rng, 12, 6) * 1000,
                "pp": _sum_dice(rng, 8, 6) * 1000,
            }
            valuables = [
                f"{_sum_dice(rng, 1, 8)}x 2,500 gp art objects / 5,000 gp gems"
            ]
            magic_guidance = [
                "1 Legendary or Very Rare item plus 1d4 top-tier consumables."
            ]
        else:
            coins = {
                "gp": _sum_dice(rng, 1, 6) * 1000,
                "pp": _sum_dice(rng, 2, 6) * 100,
            }

    return TreasureAward(
        challenge_rating=challenge_rating.strip(),
        tier=tier,
        is_hoard=is_hoard,
        coins=coins,
        valuables=valuables,
        magic_item_guidance=magic_guidance,
    )


# Reference monster statistics by Challenge Rating:
# (expected_ac, hp_min, hp_max, expected_attack_bonus, dpr_min, dpr_max).
_CR_MONSTER_BENCHMARKS: Mapping[str, tuple[int, int, int, int, int, int]] = (
    MappingProxyType(
        {
            "0": (13, 1, 6, 3, 0, 1),
            "1/8": (13, 7, 35, 3, 2, 3),
            "1/4": (13, 36, 49, 3, 4, 5),
            "1/2": (13, 50, 70, 3, 6, 8),
            "1": (13, 71, 85, 3, 9, 14),
            "2": (13, 86, 100, 3, 15, 20),
            "3": (13, 101, 115, 4, 21, 26),
            "4": (14, 116, 130, 5, 27, 32),
            "5": (15, 131, 145, 6, 33, 38),
            "6": (15, 146, 160, 6, 39, 44),
            "7": (15, 161, 175, 6, 45, 50),
            "8": (16, 176, 190, 7, 51, 56),
            "9": (16, 191, 205, 7, 57, 62),
            "10": (17, 206, 220, 7, 63, 68),
            "11": (17, 221, 235, 8, 69, 74),
            "12": (17, 236, 250, 8, 75, 80),
            "13": (18, 251, 265, 8, 81, 86),
            "14": (18, 266, 280, 8, 87, 92),
            "15": (18, 281, 295, 8, 93, 98),
            "16": (18, 296, 310, 9, 99, 104),
            "17": (19, 311, 325, 10, 105, 110),
            "18": (19, 326, 340, 10, 111, 116),
            "19": (19, 341, 355, 10, 117, 122),
            "20": (19, 356, 400, 10, 123, 140),
        }
    )
)


class MonsterValidationResult(pydantic.BaseModel):
    """Outcome of checking a custom 5e monster against CR benchmark bands."""

    name: str
    challenge_rating: str
    xp: int
    proficiency_bonus: int
    in_band: bool
    expected_benchmarks: dict[str, str | int]
    findings: list[str] = pydantic.Field(default_factory=list)


def validate_custom_monster(
    *,
    name: str,
    challenge_rating: str,
    armor_class: int,
    hit_points: int,
    attack_bonus: int,
    damage_per_round: int,
) -> MonsterValidationResult:
    """Validates a homebrew 5e monster against CR 0..20 balance bands."""
    cleaned_cr = challenge_rating.strip()
    if cleaned_cr not in _CR_MONSTER_BENCHMARKS:
        raise ValueError(
            f"Custom monster validation supports CR 0..20, got {challenge_rating!r}."
        )
    exp_ac, hp_min, hp_max, exp_atk, dpr_min, dpr_max = _CR_MONSTER_BENCHMARKS[
        cleaned_cr
    ]
    findings: list[str] = []
    if abs(armor_class - exp_ac) > 3:
        findings.append(
            f"AC {armor_class} diverges from CR {cleaned_cr} benchmark ({exp_ac})."
        )
    if hit_points < int(hp_min * 0.5) or hit_points > int(hp_max * 1.5):
        findings.append(
            f"HP {hit_points} is far outside CR {cleaned_cr} band ({hp_min}-{hp_max})."
        )
    if abs(attack_bonus - exp_atk) > 3:
        findings.append(
            f"Attack bonus +{attack_bonus} diverges from CR {cleaned_cr} "
            f"benchmark (+{exp_atk})."
        )
    if damage_per_round > int(max(dpr_max, 2) * 1.5):
        findings.append(
            f"Damage/round ({damage_per_round}) risks one-shotting PCs for CR "
            f"{cleaned_cr} (band {dpr_min}-{dpr_max})."
        )
    elif damage_per_round < int(dpr_min * 0.4):
        findings.append(
            f"Damage/round ({damage_per_round}) is very low for CR {cleaned_cr} "
            f"(band {dpr_min}-{dpr_max})."
        )

    return MonsterValidationResult(
        name=name.strip() or "Custom Monster",
        challenge_rating=cleaned_cr,
        xp=cr_to_xp(cleaned_cr),
        proficiency_bonus=proficiency_bonus(parse_cr(cleaned_cr)),
        in_band=not findings,
        expected_benchmarks={
            "armor_class": exp_ac,
            "hit_points_band": f"{hp_min}-{hp_max}",
            "attack_bonus": exp_atk,
            "damage_per_round_band": f"{dpr_min}-{dpr_max}",
        },
        findings=findings,
    )
