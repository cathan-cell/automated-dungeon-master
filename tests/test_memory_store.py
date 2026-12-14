"""Unit tests for vector memory, Vertex AI Search adapter, and async consolidation."""

from __future__ import annotations

import asyncio
import pathlib
import tempfile
import unittest
from types import SimpleNamespace

from automated_dungeon_master import campaign_store, memory_store


class _FakeVertexSearchClient:
    """Mock Discovery Engine SearchServiceClient returning one synthetic hit."""

    def __init__(self) -> None:
        self.last_request: dict[str, object] = {}

    def search(self, request: dict[str, object]) -> list[SimpleNamespace]:
        self.last_request = dict(request)
        doc = SimpleNamespace(
            id="faction:drowned_choir",
            derived_struct_data={
                "entity_type": "faction",
                "title": "Drowned Choir",
                "snippet": "Sea-cultists preparing the abyssal beacon ritual.",
            },
        )
        return [SimpleNamespace(document=doc)]


class MemoryStoreTest(unittest.TestCase):

    def test_local_vector_store_indexes_persists_and_retrieves(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            camp_dir = pathlib.Path(tmp_dir)
            store = campaign_store.CampaignStore(camp_dir)
            store.create_campaign(title="Saltmere Chronicles")
            store.upsert_faction(
                name="Drowned Choir",
                goal="Reignite the abyssal beacon under the sunken lighthouse.",
                clock_name="Beacon Awakening",
                clock_progress=2,
                clock_max=6,
            )
            store.upsert_npc(
                name="Harbormaster Corin",
                role="Port Warden",
                motivation="Protect smuggler manifests.",
            )

            index_path = camp_dir / memory_store.MEMORY_INDEX_FILENAME
            mem = memory_store.LocalVectorMemoryStore(index_path)
            count = mem.index_campaign_state(store.load())
            self.assertGreaterEqual(count, 2)
            self.assertTrue(index_path.is_file())

            # Reload from disk to verify persistence.
            reloaded = memory_store.LocalVectorMemoryStore(index_path)
            hits = reloaded.semantic_search("abyssal beacon lighthouse", top_k=3)
            self.assertTrue(hits)
            self.assertEqual("faction:drowned_choir", hits[0].doc_id)

    def test_vertex_ai_search_adapter_queries_discovery_engine_client(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            local = memory_store.LocalVectorMemoryStore(
                pathlib.Path(tmp_dir) / memory_store.MEMORY_INDEX_FILENAME
            )
            fake_client = _FakeVertexSearchClient()
            adapter = memory_store.VertexAiSearchMemoryStore(
                project_id="demo-project",
                location="global",
                datastore_id="dm-memory-ds",
                local_fallback=local,
                search_client=fake_client,
            )
            hits = adapter.semantic_search("beacon ritual", top_k=2)
            self.assertEqual(1, len(hits))
            self.assertEqual("Drowned Choir", hits[0].title)
            self.assertIn(
                "projects/demo-project/locations/global/",
                str(fake_client.last_request["serving_config"]),
            )

    def test_async_memory_consolidator_indexes_and_compacts_old_sessions(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            camp_dir = pathlib.Path(tmp_dir)
            store = campaign_store.CampaignStore(camp_dir)
            store.create_campaign(title="Long Campaign")
            for num in range(1, 6):
                store.record_session_recap(
                    session_number=num,
                    title=f"Episode {num}",
                    player_recap=f"Heroes completed arc milestone {num}.",
                    dm_notes=f"Internal note {num}.",
                    markdown_content=f"# Session {num} Recap\n",
                )

            mem = memory_store.LocalVectorMemoryStore(
                camp_dir / memory_store.MEMORY_INDEX_FILENAME
            )

            async def _run_bg() -> int:
                consolidator = memory_store.AsyncMemoryConsolidator(
                    mem, sliding_window_size=3
                )
                consolidator.schedule_consolidation(store.load())
                await consolidator.close()
                return consolidator.completed_jobs

            completed = asyncio.run(_run_bg())
            self.assertEqual(1, completed)
            arc_hits = mem.semantic_search(
                "arc milestone 1", entity_type="arc_summary"
            )
            self.assertEqual(1, len(arc_hits))
            self.assertIn("Sessions 1-2", arc_hits[0].title)

            # Verify render_campaign_brief compacts older sessions & respects budget.
            brief = campaign_store.render_campaign_brief(
                store.load(), max_recent_sessions=3, max_brief_chars=400
            )
            self.assertLessEqual(len(brief), 400)
            self.assertIn("semantic_search_memory", brief)


if __name__ == "__main__":
    unittest.main()
