"""Unit tests for human-in-the-loop (HITL) tool confirmation hooks."""

from __future__ import annotations

import pathlib
import tempfile
import unittest
from collections.abc import AsyncGenerator, Sequence

import pydantic
from google.adk.models import base_llm
from google.adk.models import llm_request as llm_request_lib
from google.adk.models import llm_response as llm_response_lib
from google.genai import types
from typing_extensions import override

from automated_dungeon_master import (
    campaign_models,
    campaign_store,
    dm_agents,
    dm_tools,
    hitl,
)


class _HitlTestLlm(base_llm.BaseLlm):
    """Scripted LLM proposing a high-stakes NPC death then reacting cleanly."""

    _turns: list[types.Content] = pydantic.PrivateAttr(default_factory=list)

    def __init__(self, turns: Sequence[types.Content]):
        super().__init__(model="hitl-fake")
        self._turns = list(turns)

    @override
    async def generate_content_async(
        self,
        llm_request: llm_request_lib.LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[llm_response_lib.LlmResponse, None]:
        del llm_request, stream
        yield llm_response_lib.LlmResponse(content=self._turns.pop(0))


class HitlTest(unittest.TestCase):

    def test_assess_high_stakes_reason_classifies_risky_vs_safe_calls(self):
        self.assertIsNotNone(
            hitl.assess_high_stakes_reason(
                "upsert_npc", {"name": "Corin", "status": "dead"}
            )
        )
        self.assertIsNone(
            hitl.assess_high_stakes_reason(
                "upsert_npc", {"name": "Corin", "attitude": "friendly"}
            )
        )
        self.assertIsNotNone(
            hitl.assess_high_stakes_reason(
                "advance_faction_clock", {"faction_id": "choir", "delta": 2}
            )
        )
        self.assertIsNone(
            hitl.assess_high_stakes_reason(
                "advance_faction_clock", {"faction_id": "choir", "delta": 1}
            )
        )
        self.assertIsNotNone(
            hitl.assess_high_stakes_reason(
                "upsert_quest", {"title": "Lanterns", "status": "failed"}
            )
        )

    def test_hitl_before_tool_callback_blocks_denied_high_stakes_mutation(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = campaign_store.CampaignStore(pathlib.Path(tmp_dir))
            store.create_campaign(title="HITL Test")
            store.upsert_npc(name="Harbormaster Corin", status="alive")

            seen_requests: list[hitl.ConfirmationRequest] = []

            def _deny(req: hitl.ConfirmationRequest) -> bool:
                seen_requests.append(req)
                return False

            recap_json = campaign_models.StructuredRecap(
                episode_title="Spared at the Docks",
                player_recap="Corin survived the ambush.",
                hooks_for_next_session=["Check on Corin"],
            ).model_dump_json()

            fake_llm = _HitlTestLlm(
                [
                    types.Content(
                        role="model",
                        parts=[
                            types.Part(
                                function_call=types.FunctionCall(
                                    id="kill_corin",
                                    name="upsert_npc",
                                    args={
                                        "name": "Harbormaster Corin",
                                        "status": "dead",
                                    },
                                )
                            )
                        ],
                    ),
                    types.Content(
                        role="model",
                        parts=[
                            types.Part(
                                text="Skipped killing Corin per DM denial."
                            )
                        ],
                    ),
                    types.Content(
                        role="model", parts=[types.Part(text=recap_json)]
                    ),
                ]
            )

            dm_agents.run_session_recap(
                store,
                fake_llm,
                raw_notes="Corin fell during the dock skirmish.",
                confirmation_handler=_deny,
                require_confirmation=True,
            )

            self.assertEqual(1, len(seen_requests))
            self.assertEqual("upsert_npc", seen_requests[0].tool_name)
            # Because human denied confirmation, Corin remains ALIVE!
            self.assertEqual(
                campaign_models.NpcStatus.ALIVE,
                store.load().npcs["harbormaster_corin"].status,
            )

    def test_cli_confirmation_handler_and_native_adk_tool_wrapper(self):
        outputs: list[str] = []
        handler = hitl.make_cli_confirmation_handler(
            input_fn=lambda _: "yes",
            output_fn=outputs.append,
        )
        approved = handler(
            hitl.ConfirmationRequest(
                tool_name="upsert_npc",
                reason="NPC death",
                args={"name": "Corin", "status": "dead"},
            )
        )
        self.assertTrue(approved)
        self.assertTrue(any("HITL CONFIRMATION REQUIRED" in o for o in outputs))

        with tempfile.TemporaryDirectory() as tmp_dir:
            store = campaign_store.CampaignStore(pathlib.Path(tmp_dir))
            store.create_campaign(title="Wrap Test")
            bundle = dm_tools.DmToolBundle(store)
            wrapped = hitl.wrap_tool_with_adk_confirmation(bundle.upsert_npc)
            self.assertEqual("upsert_npc", wrapped.name)


if __name__ == "__main__":
    unittest.main()
