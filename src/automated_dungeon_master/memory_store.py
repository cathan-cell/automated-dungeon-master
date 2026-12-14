"""Vector memory store, Vertex AI Search adapter, and async memory consolidator.

Addresses context scaling and persistent semantic memory:
- ``CampaignMemoryStore`` protocol for pluggable vector/search backends.
- ``LocalVectorMemoryStore``: zero-credential persisted dense vector index
  supporting deterministic local hashed embeddings as well as pluggable live
  embedding models (e.g., Gemini ``text-embedding-004``).
- ``VertexAiSearchMemoryStore``: optional cloud adapter targeting Google Cloud
  Vertex AI Search (Discovery Engine) when ``VERTEX_AI_SEARCH_DATASTORE_ID``
  is configured, with seamless fallback to the local vector index.
- ``AsyncMemoryConsolidator``: non-blocking background ``asyncio.Task`` queue
  that indexes Campaign Bible mutations and compacts older session episodes
  outside the active turn critical path.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import math
import os
import pathlib
import re
from collections.abc import Callable, Sequence
from typing import Any, Protocol

import pydantic

from automated_dungeon_master import campaign_models

logger = logging.getLogger(__name__)

MEMORY_INDEX_FILENAME = "memory_index.json"
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
_DEFAULT_VECTOR_DIM = 128


class MemoryDocument(pydantic.BaseModel):
    """Single indexed Campaign Bible or episodic memory record."""

    doc_id: str = pydantic.Field(min_length=1)
    entity_type: str = pydantic.Field(min_length=1)
    title: str = pydantic.Field(min_length=1)
    content: str = pydantic.Field(min_length=1)
    metadata: dict[str, str] = pydantic.Field(default_factory=dict)
    embedding: list[float] = pydantic.Field(default_factory=list)


class MemorySearchHit(pydantic.BaseModel):
    """Ranked semantic search hit returned by a CampaignMemoryStore."""

    doc_id: str
    entity_type: str
    title: str
    snippet: str
    score: float
    metadata: dict[str, str] = pydantic.Field(default_factory=dict)


class CampaignMemoryStore(Protocol):
    """Pluggable persistent vector / semantic search store for campaign lore."""

    def index_campaign_state(
        self, state: campaign_models.CampaignState
    ) -> int:
        """Indexes all entities, clues, timeline events, and recaps from ``state``."""

    def upsert_document(self, doc: MemoryDocument) -> None:
        """Inserts or updates a single memory document and persists the index."""

    def semantic_search(
        self,
        query: str,
        *,
        top_k: int = 5,
        entity_type: str = "",
    ) -> list[MemorySearchHit]:
        """Returns the top-k semantically relevant memories for ``query``."""


def deterministic_embed_text(
    text: str, *, dim: int = _DEFAULT_VECTOR_DIM
) -> list[float]:
    """Computes a deterministic L2-normalized dense vector via feature hashing.

    Combines unigram tokens and character trigrams so partial/inflected matches
    yield strong cosine similarity completely offline without external APIs.
    """
    vec = [0.0] * dim
    tokens = _TOKEN_PATTERN.findall(text.lower())
    if not tokens:
        return vec

    features: list[str] = list(tokens)
    for token in tokens:
        if len(token) >= 4:
            for idx in range(len(token) - 2):
                features.append(f"3g:{token[idx : idx + 3]}")

    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        weight = 1.5 if not feat.startswith("3g:") else 0.5
        vec[bucket] += sign * weight

    norm = math.sqrt(sum(val * val for val in vec))
    if norm == 0.0:
        return vec
    return [round(val / norm, 6) for val in vec]


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Computes cosine similarity between two equal-length dense vectors."""
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def extract_documents_from_state(
    state: campaign_models.CampaignState,
) -> list[MemoryDocument]:
    """Converts a CampaignState into structured MemoryDocument entries."""
    docs: list[MemoryDocument] = []

    for npc in state.npcs.values():
        content = (
            f"NPC {npc.name} ({npc.role}). Status: {npc.status.value}. "
            f"Attitude: {npc.attitude.value}. Location: {npc.location_id}. "
            f"Faction: {npc.faction_id}. Personality: {npc.personality}. "
            f"Motivation: {npc.motivation}. Secret: {npc.secret}. "
            f"Notes: {' '.join(npc.notes)}"
        )
        docs.append(
            MemoryDocument(
                doc_id=f"npc:{npc.npc_id}",
                entity_type="npc",
                title=npc.name,
                content=content,
                metadata={
                    "entity_id": npc.npc_id,
                    "status": npc.status.value,
                    "attitude": npc.attitude.value,
                },
            )
        )

    for faction in state.factions.values():
        content = (
            f"Faction {faction.name}. Disposition: {faction.disposition_to_party.value}. "
            f"Summary: {faction.summary}. Goal: {faction.goal}. "
            f"Clock: {faction.clock_name} ({faction.clock_progress}/{faction.clock_max}). "
            f"Resources: {', '.join(faction.resources)}"
        )
        docs.append(
            MemoryDocument(
                doc_id=f"faction:{faction.faction_id}",
                entity_type="faction",
                title=faction.name,
                content=content,
                metadata={
                    "entity_id": faction.faction_id,
                    "clock": f"{faction.clock_progress}/{faction.clock_max}",
                },
            )
        )

    for loc in state.locations.values():
        content = (
            f"Location {loc.name} ({loc.location_type}, region {loc.region}). "
            f"Description: {loc.description}. Atmosphere: {loc.atmosphere}. "
            f"Features: {', '.join(loc.notable_features)}"
        )
        docs.append(
            MemoryDocument(
                doc_id=f"location:{loc.location_id}",
                entity_type="location",
                title=loc.name,
                content=content,
                metadata={
                    "entity_id": loc.location_id,
                    "location_type": loc.location_type,
                },
            )
        )

    for quest in state.quests.values():
        content = (
            f"Quest {quest.title} [{quest.status.value}]. Summary: {quest.summary}. "
            f"Stakes: {quest.stakes}. Milestones: {'; '.join(quest.milestones)}. "
            f"Clues: {'; '.join(quest.clues_discovered)}"
        )
        docs.append(
            MemoryDocument(
                doc_id=f"quest:{quest.quest_id}",
                entity_type="quest",
                title=quest.title,
                content=content,
                metadata={
                    "entity_id": quest.quest_id,
                    "status": quest.status.value,
                },
            )
        )

    for idx, event in enumerate(state.timeline):
        docs.append(
            MemoryDocument(
                doc_id=f"timeline:{event.session_number}:{idx}",
                entity_type="timeline",
                title=f"Session {event.session_number}: {event.title}",
                content=f"{event.title} ({event.in_world_date}): {event.summary}",
                metadata={"session_number": str(event.session_number)},
            )
        )

    for idx, clue in enumerate(state.secrets_and_clues_pool):
        docs.append(
            MemoryDocument(
                doc_id=f"clue:{idx}",
                entity_type="clue",
                title=f"Unrevealed Clue #{idx + 1}",
                content=clue,
            )
        )

    for rec in state.sessions:
        content = (
            f"Session {rec.session_number}: {rec.title} ({rec.in_world_date}). "
            f"Recap: {rec.player_recap}. DM Notes: {rec.dm_notes}. "
            f"Hooks: {'; '.join(rec.hooks_for_next_session)}"
        )
        docs.append(
            MemoryDocument(
                doc_id=f"session:{rec.session_number}",
                entity_type="session",
                title=f"Session {rec.session_number}: {rec.title}",
                content=content,
                metadata={"session_number": str(rec.session_number)},
            )
        )

    return docs


class LocalVectorMemoryStore:
    """Persisted local dense-vector memory store with pluggable embedder.

    Stores documents and normalized float embeddings in
    ``<campaign_dir>/memory_index.json`` so semantic retrieval works cleanly
    across sessions with zero external infrastructure.
    """

    def __init__(
        self,
        index_path: pathlib.Path | str,
        *,
        embed_fn: Callable[[str], list[float]] = deterministic_embed_text,
    ):
        self.index_path = pathlib.Path(index_path)
        self._embed_fn = embed_fn
        self._docs: dict[str, MemoryDocument] = {}
        self._load_if_exists()

    def _load_if_exists(self) -> None:
        if not self.index_path.is_file():
            return
        raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        for item in raw.get("documents", []):
            doc = MemoryDocument.model_validate(item)
            self._docs[doc.doc_id] = doc

    def _persist(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "documents": [
                doc.model_dump() for doc in self._docs.values()
            ],
        }
        self.index_path.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )

    def document_count(self) -> int:
        """Returns the number of currently indexed memory documents."""
        return len(self._docs)

    def upsert_document(self, doc: MemoryDocument) -> None:
        """Embeds and persists a single memory document."""
        embedded = doc.model_copy(
            update={
                "embedding": doc.embedding
                or self._embed_fn(f"{doc.title}\n{doc.content}")
            }
        )
        self._docs[embedded.doc_id] = embedded
        self._persist()

    def index_campaign_state(
        self, state: campaign_models.CampaignState
    ) -> int:
        """Re-indexes all Campaign Bible entities and recaps into the vector store."""
        fresh_docs = extract_documents_from_state(state)
        next_map: dict[str, MemoryDocument] = {}
        # Preserve manually consolidated episodic summaries across re-indexes.
        for doc_id, existing in self._docs.items():
            if existing.entity_type == "arc_summary":
                next_map[doc_id] = existing
        for doc in fresh_docs:
            embedded = doc.model_copy(
                update={"embedding": self._embed_fn(f"{doc.title}\n{doc.content}")}
            )
            next_map[embedded.doc_id] = embedded
        self._docs = next_map
        self._persist()
        return len(self._docs)

    def semantic_search(
        self,
        query: str,
        *,
        top_k: int = 5,
        entity_type: str = "",
    ) -> list[MemorySearchHit]:
        """Ranks indexed memories by cosine similarity to ``query``."""
        cleaned = query.strip()
        if not cleaned or not self._docs:
            return []
        query_vec = self._embed_fn(cleaned)
        type_filter = entity_type.strip().lower()
        scored: list[tuple[float, MemoryDocument]] = []
        for doc in self._docs.values():
            if type_filter and doc.entity_type.lower() != type_filter:
                continue
            sim = _cosine_similarity(query_vec, doc.embedding)
            if sim > 0.0:
                scored.append((sim, doc))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            MemorySearchHit(
                doc_id=doc.doc_id,
                entity_type=doc.entity_type,
                title=doc.title,
                snippet=doc.content[:240],
                score=round(score, 4),
                metadata=dict(doc.metadata),
            )
            for score, doc in scored[: max(1, top_k)]
        ]


class VertexAiSearchMemoryStore:
    """Google Cloud Vertex AI Search (Discovery Engine) memory store adapter.

    Delegates semantic search to a configured Vertex AI Search data store when
    available, and maintains a local vector mirror so writes and offline tests
    keep working transparently.
    """

    def __init__(
        self,
        *,
        project_id: str,
        location: str,
        datastore_id: str,
        local_fallback: LocalVectorMemoryStore,
        search_client: Any | None = None,
    ):
        self._project_id = project_id.strip()
        self._location = location.strip() or "global"
        self._datastore_id = datastore_id.strip()
        self._local = local_fallback
        self._search_client = search_client

    @property
    def serving_config(self) -> str:
        """Fully-qualified Vertex AI Search serving_config resource path."""
        return (
            f"projects/{self._project_id}/locations/{self._location}/"
            f"collections/default_collection/dataStores/{self._datastore_id}/"
            "servingConfigs/default_search"
        )

    def _get_client(self) -> Any:
        if self._search_client is not None:
            return self._search_client
        from google.cloud import discoveryengine_v1  # type: ignore[import-not-found]

        self._search_client = discoveryengine_v1.SearchServiceClient()
        return self._search_client

    def index_campaign_state(
        self, state: campaign_models.CampaignState
    ) -> int:
        """Updates the local vector mirror for immediate consistency."""
        return self._local.index_campaign_state(state)

    def upsert_document(self, doc: MemoryDocument) -> None:
        """Upserts ``doc`` into the local mirror."""
        self._local.upsert_document(doc)

    def semantic_search(
        self,
        query: str,
        *,
        top_k: int = 5,
        entity_type: str = "",
    ) -> list[MemorySearchHit]:
        """Queries Vertex AI Search and falls back to the local vector store on error."""
        try:
            client = self._get_client()
            response = client.search(
                request={
                    "serving_config": self.serving_config,
                    "query": query,
                    "page_size": max(1, top_k),
                }
            )
            hits: list[MemorySearchHit] = []
            for rank, result in enumerate(response, start=1):
                doc_data = dict(
                    getattr(result.document, "derived_struct_data", {}) or {}
                )
                doc_type = str(doc_data.get("entity_type", "lore"))
                if entity_type and doc_type.lower() != entity_type.lower():
                    continue
                hits.append(
                    MemorySearchHit(
                        doc_id=str(getattr(result.document, "id", f"vais:{rank}")),
                        entity_type=doc_type,
                        title=str(doc_data.get("title", "Campaign Memory")),
                        snippet=str(doc_data.get("snippet", ""))[:240],
                        score=round(1.0 / rank, 4),
                    )
                )
            if hits:
                return hits[: max(1, top_k)]
        except (ImportError, OSError, RuntimeError, ValueError) as err:  # pragma: no cover - SDK fallback
            logger.warning(
                "Vertex AI Search query failed (%s); falling back to local vector store.",
                err,
            )
        return self._local.semantic_search(
            query, top_k=top_k, entity_type=entity_type
        )


def build_memory_store(campaign_dir: pathlib.Path | str) -> CampaignMemoryStore:
    """Constructs VertexAiSearchMemoryStore when configured, else LocalVectorMemoryStore."""
    local_store = LocalVectorMemoryStore(
        pathlib.Path(campaign_dir) / MEMORY_INDEX_FILENAME
    )
    datastore_id = os.environ.get("VERTEX_AI_SEARCH_DATASTORE_ID", "").strip()
    project_id = os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
    location = os.environ.get("VERTEX_AI_SEARCH_LOCATION", "global").strip()
    if datastore_id and project_id:
        return VertexAiSearchMemoryStore(
            project_id=project_id,
            location=location,
            datastore_id=datastore_id,
            local_fallback=local_store,
        )
    return local_store


class AsyncMemoryConsolidator:
    """Background ``asyncio.Task`` worker for non-blocking memory indexing & compaction.

    Runs asynchronously alongside agent workflows and interactive chat turns:
    - Re-indexes mutated CampaignState records into the vector memory store.
    - Compacts older session records beyond ``sliding_window_size`` into a
      concise ``arc_summary`` memory document to prevent context bloat.
    """

    def __init__(
        self,
        memory_store: CampaignMemoryStore,
        *,
        sliding_window_size: int = 3,
    ):
        self._memory_store = memory_store
        self._sliding_window_size = max(1, sliding_window_size)
        self._queue: asyncio.Queue[campaign_models.CampaignState | None] = (
            asyncio.Queue()
        )
        self._worker_task: asyncio.Task[None] | None = None
        self.completed_jobs: int = 0

    def start(self) -> None:
        """Starts the background consolidation task on the active event loop."""
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(
                self._worker_loop(), name="campaign-memory-consolidator"
            )

    def schedule_consolidation(
        self, state: campaign_models.CampaignState
    ) -> None:
        """Queues a non-blocking background vector-index and compaction job."""
        self.start()
        self._queue.put_nowait(state.model_copy(deep=True))

    async def flush(self) -> None:
        """Waits until all queued background memory jobs have completed."""
        await self._queue.join()

    async def close(self) -> None:
        """Flushes pending jobs and cleanly stops the background worker task."""
        if self._worker_task is None:
            return
        await self._queue.join()
        await self._queue.put(None)
        with contextlib.suppress(asyncio.CancelledError):
            await self._worker_task
        self._worker_task = None

    async def _worker_loop(self) -> None:
        while True:
            state = await self._queue.get()
            try:
                if state is None:
                    return
                await asyncio.to_thread(self._consolidate_sync, state)
                self.completed_jobs += 1
            except Exception:  # pragma: no cover - defensive background guard
                logger.exception("Background memory consolidation job failed.")
            finally:
                self._queue.task_done()

    def _consolidate_sync(self, state: campaign_models.CampaignState) -> None:
        self._memory_store.index_campaign_state(state)
        if len(state.sessions) > self._sliding_window_size:
            older_sessions = state.sessions[: -self._sliding_window_size]
            digest_lines = [
                f"Session {rec.session_number} ({rec.title}): "
                f"{rec.player_recap or rec.dm_notes or 'Played.'}"
                for rec in older_sessions
            ]
            self._memory_store.upsert_document(
                MemoryDocument(
                    doc_id=f"arc_summary:{state.campaign_id}",
                    entity_type="arc_summary",
                    title=(
                        f"Earlier Campaign Arcs (Sessions 1-"
                        f"{older_sessions[-1].session_number})"
                    ),
                    content=" | ".join(digest_lines),
                    metadata={
                        "compacted_sessions": str(len(older_sessions)),
                    },
                )
            )
