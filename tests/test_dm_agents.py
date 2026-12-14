"""Unit tests for ADK multi-agent workflows, revision loop, and chat."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Sequence
import pathlib
import tempfile
import unittest

from google.adk.models import base_llm
from google.adk.models import llm_request as llm_request_lib
from google.adk.models import llm_response as llm_response_lib
from google.genai import types
import pydantic
from typing_extensions import override

from automated_dungeon_master import campaign_models
from automated_dungeon_master import campaign_store
from automated_dungeon_master import dm_agents


class _ScriptedFakeLlm(base_llm.BaseLlm):
    """Deterministic ADK BaseLlm emitting pre-scripted text or tool-call turns."""

    _turns: list[types.Content] = pydantic.PrivateAttr(default_factory=list)
    _call_count: int = pydantic.PrivateAttr(default=0)

    def __init__(self, turns: Sequence[types.Content], name: str = "fake-llm"):
        super().__init__(model=name)
        self._turns = list(turns)
        self._call_count = 0

    @property
    def call_count(self) -> int:
        return self._call_count

    @override
    async def generate_content_async(
        self,
        llm_request: llm_request_lib.LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[llm_response_lib.LlmResponse, None]:
        del llm_request, stream
        self._call_count += 1
        if not self._turns:
            raise AssertionError(
                f"ScriptedFakeLlm({self.model}) ran out of scripted turns."
            )
        next_content = self._turns.pop(0)
        yield llm_response_lib.LlmResponse(content=next_content)


def _text_turn(text: str) -> types.Content:
    return types.Content(role="model", parts=[types.Part(text=text)])


def _tool_call_turn(
    tool_name: str,
    args: dict[str, object],
    call_id: str,
) -> types.Content:
    return types.Content(
        role="model",
        parts=[
            types.Part(
                function_call=types.FunctionCall(
                    id=call_id,
                    name=tool_name,
                    args=args,
                )
            )
        ],
    )


class DmAgentsWorkflowTest(unittest.TestCase):

    def setUp(self):
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._campaign_dir = pathlib.Path(self._tmp.name)
        self._store = campaign_store.CampaignStore(self._campaign_dir)
        self._store.create_campaign(
            title="Shattered Coast",
            setting_name="Saltmere Reach",
            premise="Smugglers and sea-cultists vie for a sunken lighthouse.",
            party_size=4,
            party_level=3,
        )

    def test_campaign_bootstrap_workflow_persists_mutations_and_trace(self):
        fake_llm = _ScriptedFakeLlm(
            [
                _tool_call_turn(
                    "upsert_location",
                    {
                        "name": "Saltmere Harbor",
                        "location_type": "settlement",
                        "description": "Foggy coastal port.",
                        "set_as_current": True,
                    },
                    call_id="call_loc",
                ),
                _tool_call_turn(
                    "upsert_faction",
                    {
                        "name": "Drowned Choir",
                        "goal": "Relight the sunken beacon.",
                        "clock_name": "Abyssal Tide",
                        "clock_progress": 1,
                        "clock_max": 6,
                    },
                    call_id="call_fac",
                ),
                _text_turn("Campaign Bible bootstrapped for Shattered Coast."),
            ]
        )

        result = dm_agents.run_campaign_bootstrap(self._store, fake_llm)
        self.assertEqual("campaign_bootstrap_workflow", result.workflow_name)
        self.assertIn("Campaign Bible bootstrapped", result.final_output)
        self.assertEqual(0, result.continuity_warnings)
        self.assertEqual(2, result.tool_calls_count)
        self.assertTrue(result.state_diff.has_changes)
        self.assertIsNotNone(result.trace_path)
        assert result.trace_path is not None
        self.assertTrue(result.trace_path.is_file())
        self.assertTrue(self._store.list_snapshots())

        state = self._store.load()
        self.assertIn("saltmere_harbor", state.locations)
        self.assertEqual("saltmere_harbor", state.current_location_id)
        self.assertIn("drowned_choir", state.factions)

    def test_session_prep_revision_loop_and_per_role_models(self):
        tool_llm = _ScriptedFakeLlm(
            [
                _tool_call_turn(
                    "evaluate_encounter_difficulty",
                    {"monsters_spec": "goblin:4,bugbear:1"},
                    call_id="call_enc",
                ),
                _text_turn(
                    "## Encounter Packet\n- 4x Goblin + 1x Bugbear (Medium, 800 XP)"
                ),
                _text_turn(
                    campaign_models.ContinuityAuditVerdict(
                        passed=False,
                        blocking_issues=[
                            "Used deceased NPC Lord Vance as alive."
                        ],
                        revision_instructions="Replace Lord Vance with Corin.",
                    ).model_dump_json()
                ),
                _text_turn(
                    campaign_models.ContinuityAuditVerdict(
                        passed=True,
                        confirmed_anchors=[
                            "Harbormaster Corin leads dock briefing"
                        ],
                        clocks_to_watch=["Drowned Choir 1/6"],
                    ).model_dump_json()
                ),
            ],
            name="tool-fake",
        )
        author_llm = _ScriptedFakeLlm(
            [
                _text_turn(
                    "# Session 1: Lanterns of the Tide\n\n"
                    "Lord Vance meets the party at dawn.\n"
                ),
                _text_turn(
                    "# Session 1: Lanterns of the Tide\n\n"
                    "Harbormaster Corin meets the party at dawn.\n"
                ),
            ],
            name="author-fake",
        )

        result = dm_agents.run_session_prep(
            self._store,
            dm_agents.ModelConfig(author_model=author_llm, tool_model=tool_llm),
            focus="Investigate the harbor beacon.",
            max_revisions=2,
        )
        self.assertEqual("session_prep_workflow", result.workflow_name)
        self.assertEqual(1, result.revision_count)
        self.assertEqual(2, author_llm.call_count)
        self.assertEqual(4, tool_llm.call_count)
        self.assertIn("Harbormaster Corin meets the party", result.final_output)
        self.assertIn("Continuity Review (PASSED)", result.final_output)
        self.assertEqual(1, len(result.artifact_paths))
        self.assertTrue(result.artifact_paths[0].is_file())

        state = self._store.load()
        self.assertEqual(1, len(state.sessions))
        self.assertEqual("Lanterns of the Tide", state.sessions[0].title)
        self.assertEqual("sessions/session_001.md", state.sessions[0].prep_file)

    def test_session_recap_workflow_structured_schema_and_clock_updates(self):
        self._store.upsert_faction(
            name="Drowned Choir",
            clock_name="Abyssal Tide",
            clock_progress=1,
            clock_max=6,
        )
        self._store.upsert_npc(
            name="Harbormaster Corin",
            role="Dock Master",
            attitude="neutral",
        )

        fake_llm = _ScriptedFakeLlm(
            [
                _tool_call_turn(
                    "advance_faction_clock",
                    {
                        "faction_id": "drowned_choir",
                        "delta": 2,
                        "reason": "Ritual on the reef went uninterrupted.",
                    },
                    call_id="call_clock",
                ),
                _tool_call_turn(
                    "upsert_npc",
                    {
                        "name": "Harbormaster Corin",
                        "attitude": "allied",
                        "note": "Grateful after party saved the harbor watch.",
                    },
                    call_id="call_npc",
                ),
                _text_turn(
                    "Applied Drowned Choir clock +2 and Corin attitude shift."
                ),
                _text_turn(
                    campaign_models.StructuredRecap(
                        episode_title="Reef of Whispers",
                        player_recap=(
                            "The party defended the docks and recovered a cult sigil."
                        ),
                        dm_continuity_notes="Corin is now allied with the party.",
                        off_screen_updates=["Drowned Choir clock rose to 3/6."],
                        hooks_for_next_session=[
                            "Sail to the sunken lighthouse before spring tide",
                            "Decode the brass astrolabe with Corin",
                        ],
                    ).model_dump_json()
                ),
            ]
        )

        result = dm_agents.run_session_recap(
            self._store,
            fake_llm,
            raw_notes="Party saved Corin at docks; ignored cult ritual on reef.",
            xp_awarded_per_pc=450,
            loot_awarded=["Brass Astrolabe"],
            in_world_date="Day 4",
        )
        self.assertEqual("session_recap_workflow", result.workflow_name)
        self.assertEqual(1, len(result.artifact_paths))
        self.assertTrue(result.artifact_paths[0].is_file())
        self.assertTrue(result.state_diff.has_changes)

        state = self._store.load()
        self.assertEqual(1, state.current_session_number)
        self.assertEqual("Day 4", state.current_in_world_date)
        self.assertEqual(3, state.factions["drowned_choir"].clock_progress)
        self.assertEqual(
            campaign_models.NpcAttitude.ALLIED,
            state.npcs["harbormaster_corin"].attitude,
        )
        self.assertEqual(
            [
                "Sail to the sunken lighthouse before spring tide",
                "Decode the brass astrolabe with Corin",
            ],
            state.sessions[0].hooks_for_next_session,
        )
        self.assertIn("Brass Astrolabe", state.party_inventory_highlights)

    def test_dry_run_recap_computes_diff_without_mutating_real_store(self):
        self._store.upsert_faction(
            name="Drowned Choir",
            clock_name="Abyssal Tide",
            clock_progress=1,
            clock_max=6,
        )
        fake_llm = _ScriptedFakeLlm(
            [
                _tool_call_turn(
                    "advance_faction_clock",
                    {
                        "faction_id": "drowned_choir",
                        "delta": 3,
                        "reason": "Dry run test tick.",
                    },
                    call_id="call_dry",
                ),
                _text_turn("Applied staged mutations."),
                _text_turn(
                    campaign_models.StructuredRecap(
                        episode_title="Staged Preview",
                        player_recap="Preview narrative.",
                        hooks_for_next_session=["Next hook"],
                    ).model_dump_json()
                ),
            ]
        )

        result = dm_agents.run_session_recap(
            self._store,
            fake_llm,
            raw_notes="Test dry run.",
            dry_run=True,
        )
        self.assertTrue(result.dry_run)
        self.assertEqual((), result.artifact_paths)
        self.assertIsNone(result.trace_path)
        self.assertTrue(result.state_diff.has_changes)
        self.assertIn("clock 1/6->4/6", "\n".join(result.state_diff.changes))

        real_state = self._store.load()
        self.assertEqual(0, real_state.current_session_number)
        self.assertEqual(1, real_state.factions["drowned_choir"].clock_progress)

    def test_chat_session_multi_turn_round_trip(self):
        fake_llm = _ScriptedFakeLlm(
            [
                _text_turn(
                    "Roll a DC 15 Investigation check to spot the loose tile."
                ),
                _text_turn(
                    "Inside lies a damp ledger bearing the Drowned Choir seal."
                ),
            ]
        )
        chat = dm_agents.DmChatSession(self._store, fake_llm)

        async def _conversation() -> tuple[str, str]:
            first = await chat.send_async(
                "What DC to spot the hidden compartment?"
            )
            second = await chat.send_async(
                "The rogue rolled 18, what is inside?"
            )
            return first, second

        first_reply, second_reply = asyncio.run(_conversation())
        self.assertIn("DC 15", first_reply)
        self.assertIn("Drowned Choir", second_reply)


if __name__ == "__main__":
    unittest.main()
