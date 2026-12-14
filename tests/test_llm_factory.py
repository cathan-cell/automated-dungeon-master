"""Unit tests for public LLM factory and offline SyntheticDemoLlm."""

from __future__ import annotations

import os
import pathlib
import tempfile
import unittest
from unittest import mock

from automated_dungeon_master import campaign_store
from automated_dungeon_master import dm_agents
from automated_dungeon_master import llm_factory


class LlmFactoryTest(unittest.TestCase):

    def test_build_model_demo_requires_no_env_vars(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            model = llm_factory.build_model(backend=llm_factory.ModelBackend.DEMO)
        self.assertIsInstance(model, llm_factory.SyntheticDemoLlm)

    def test_build_model_gemini_api_validates_api_key(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "GOOGLE_API_KEY"):
                llm_factory.build_model(
                    model_name="gemini-2.5-flash",
                    backend=llm_factory.ModelBackend.GEMINI_API,
                )

        with mock.patch.dict(
            os.environ, {"GOOGLE_API_KEY": "synthetic-test-placeholder"}, clear=True
        ):
            model = llm_factory.build_model(
                model_name="gemini-2.5-flash",
                backend=llm_factory.ModelBackend.GEMINI_API,
            )
        self.assertEqual("gemini-2.5-flash", model)

    def test_build_model_vertex_ai_validates_project_and_location(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "GOOGLE_CLOUD_PROJECT"):
                llm_factory.build_model(
                    model_name="gemini-2.5-flash",
                    backend=llm_factory.ModelBackend.VERTEX_AI,
                )

        with mock.patch.dict(
            os.environ,
            {
                "GOOGLE_CLOUD_PROJECT": "example-project",
                "GOOGLE_CLOUD_LOCATION": "us-central1",
            },
            clear=True,
        ):
            model = llm_factory.build_model(
                model_name="gemini-2.5-flash",
                backend=llm_factory.ModelBackend.VERTEX_AI,
            )
        self.assertEqual("gemini-2.5-flash", model)

    def test_build_model_empty_name_raises(self):
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            llm_factory.build_model(
                model_name="   ",
                backend=llm_factory.ModelBackend.DEMO,
            )

    def test_synthetic_demo_llm_runs_full_bootstrap_prep_recap_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = campaign_store.CampaignStore(pathlib.Path(tmp_dir))
            store.create_campaign(
                title="Synthetic Demo Campaign",
                party_size=4,
                party_level=3,
            )
            demo_model = llm_factory.build_model(
                backend=llm_factory.ModelBackend.DEMO
            )

            boot = dm_agents.run_campaign_bootstrap(store, demo_model)
            self.assertEqual(0, boot.continuity_warnings)
            self.assertGreaterEqual(boot.tool_calls_count, 5)
            state = store.load()
            self.assertIn("saltmere_harbor", state.locations)
            self.assertIn("sunken_beacon_shoals", state.locations)
            self.assertIn("drowned_choir", state.factions)
            self.assertIn("harbormaster_corin", state.npcs)

            prep = dm_agents.run_session_prep(store, demo_model)
            self.assertIn("Continuity Review (PASSED)", prep.final_output)
            self.assertEqual(1, len(prep.artifact_paths))

            recap = dm_agents.run_session_recap(
                store,
                demo_model,
                raw_notes="Party investigated the harbor manifest.",
            )
            self.assertIn("Echoes Beneath the Fogbell", recap.final_output)
            self.assertEqual(2, store.load().factions["drowned_choir"].clock_progress)


if __name__ == "__main__":
    unittest.main()
