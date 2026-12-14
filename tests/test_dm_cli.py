"""Unit tests for the standalone argparse CLI entrypoint."""

from __future__ import annotations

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
from automated_dungeon_master import dm_cli
from automated_dungeon_master import llm_factory


class _SimpleFakeLlm(base_llm.BaseLlm):
    """Minimal deterministic BaseLlm for CLI command tests."""

    _replies: list[str] = pydantic.PrivateAttr(default_factory=list)

    def __init__(self, replies: Sequence[str]):
        super().__init__(model="cli-fake-llm")
        self._replies = list(replies)

    @override
    async def generate_content_async(
        self,
        llm_request: llm_request_lib.LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[llm_response_lib.LlmResponse, None]:
        del llm_request, stream
        text = self._replies.pop(0)
        yield llm_response_lib.LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text=text)])
        )


class DmCliTest(unittest.TestCase):

    def test_init_status_export_and_rollback_commands(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            campaign_dir = pathlib.Path(tmp_dir)
            outputs: list[str] = []

            init_out = dm_cli.run_cli(
                dm_cli.CliOptions(
                    command="init",
                    campaign_dir=campaign_dir,
                    campaign_title="Crown of Cinders",
                    setting_name="Emberfall",
                    party_size=4,
                    party_level=4,
                ),
                output_fn=outputs.append,
            )
            self.assertIn("Crown of Cinders", init_out)

            status_out = dm_cli.run_cli(
                dm_cli.CliOptions(command="status", campaign_dir=campaign_dir),
                output_fn=outputs.append,
            )
            self.assertIn("Crown of Cinders", status_out)
            self.assertIn("Deadly 2000", status_out)

            export_out = dm_cli.run_cli(
                dm_cli.CliOptions(command="export", campaign_dir=campaign_dir),
                output_fn=outputs.append,
            )
            self.assertIn("Exported 7 Campaign Bible Markdown files", export_out)

            store = campaign_store.CampaignStore(campaign_dir)
            store.create_snapshot(label="clean")
            store.upsert_faction(name="Ash Cult", goal="Burn the tower.")
            rollback_out = dm_cli.run_cli(
                dm_cli.CliOptions(command="rollback", campaign_dir=campaign_dir),
                output_fn=outputs.append,
            )
            self.assertIn("Rolled back", rollback_out)
            self.assertEqual({}, store.load().factions)

    def test_dry_run_recap_and_verbose_output(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            campaign_dir = pathlib.Path(tmp_dir)
            campaign_store.CampaignStore(campaign_dir).create_campaign(
                title="DryTest"
            )
            outputs: list[str] = []

            recap_json = campaign_models.StructuredRecap(
                episode_title="Harbor Raid",
                player_recap="The party fended off raiders.",
                hooks_for_next_session=["Follow the smuggler ship"],
            ).model_dump_json()

            dm_cli.run_cli(
                dm_cli.CliOptions(
                    command="recap",
                    campaign_dir=campaign_dir,
                    notes="Party defended the pier.",
                    dry_run=True,
                    verbose=True,
                ),
                model_override=_SimpleFakeLlm(["Updated nothing.", recap_json]),
                output_fn=outputs.append,
            )
            joined = "\n".join(outputs)
            self.assertIn("DRY RUN", joined)
            self.assertIn("Harbor Raid", joined)
            self.assertEqual(
                0,
                campaign_store.CampaignStore(campaign_dir)
                .load()
                .current_session_number,
            )

    def test_encounter_command_offline_math(self):
        rendered = dm_cli.run_cli(
            dm_cli.CliOptions(
                command="encounter",
                campaign_dir=None,
                party_levels="3,3,3,3",
                monsters="goblin:4,bugbear:1",
            ),
            output_fn=lambda _: None,
        )
        self.assertIn("Adjusted XP: 800", rendered)
        self.assertIn("Difficulty: MEDIUM", rendered)

    def test_recap_command_requires_notes(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            campaign_dir = pathlib.Path(tmp_dir)
            campaign_store.CampaignStore(campaign_dir).create_campaign(
                title="Test"
            )
            with self.assertRaisesRegex(
                dm_cli.CliUsageError, "--notes or --notes-file"
            ):
                dm_cli.run_cli(
                    dm_cli.CliOptions(
                        command="recap", campaign_dir=campaign_dir
                    ),
                    model_override=_SimpleFakeLlm([]),
                    output_fn=lambda _: None,
                )

    def test_chat_command_exits_cleanly_on_quit(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            campaign_dir = pathlib.Path(tmp_dir)
            campaign_store.CampaignStore(campaign_dir).create_campaign(
                title="ChatTest"
            )
            prompt_inputs = iter(["roll 1d20+5", "quit"])
            outputs: list[str] = []

            dm_cli.run_cli(
                dm_cli.CliOptions(
                    command="chat",
                    campaign_dir=campaign_dir,
                    backend=llm_factory.ModelBackend.DEMO,
                ),
                input_fn=lambda _: next(prompt_inputs),
                output_fn=outputs.append,
            )
            joined = "\n".join(outputs)
            self.assertIn("[Demo DM] Rolled", joined)
            self.assertIn("Ending DM session.", joined)

    def test_parse_args_and_main_offline_encounter(self):
        options = dm_cli.parse_args(
            [
                "encounter",
                "--party-levels",
                "5,5,5,5",
                "--monsters",
                "troll:1,ogre:2",
            ]
        )
        self.assertEqual("encounter", options.command)
        self.assertEqual("5,5,5,5", options.party_levels)
        exit_code = dm_cli.main(
            [
                "encounter",
                "--party-levels",
                "5,5,5,5",
                "--monsters",
                "troll:1,ogre:2",
            ]
        )
        self.assertEqual(0, exit_code)


if __name__ == "__main__":
    unittest.main()
