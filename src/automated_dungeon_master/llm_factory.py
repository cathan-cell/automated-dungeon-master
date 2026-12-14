"""Public LLM backend factory including an offline synthetic demo model.

Supports:
- ``demo``: Zero-credential deterministic local mock LLM that exercises every
  ADK workflow, tool call, continuity check, and structured schema offline.
- ``gemini_api``: Public Gemini Developer API (requires ``GOOGLE_API_KEY``).
- ``vertex_ai``: Google Cloud Vertex AI (requires ``GOOGLE_GENAI_USE_VERTEXAI``,
  ``GOOGLE_CLOUD_PROJECT``, and ``GOOGLE_CLOUD_LOCATION``).
"""

from __future__ import annotations

import enum
import logging
import os
from collections.abc import AsyncGenerator, Sequence
from typing import Any

from google.adk.models import base_llm
from google.adk.models import llm_request as llm_request_lib
from google.adk.models import llm_response as llm_response_lib
from google.genai import types
from typing_extensions import override

from automated_dungeon_master import campaign_models, secrets_manager

logger = logging.getLogger(__name__)

DEFAULT_DEMO_MODEL = "synthetic-dm-demo"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


class ModelBackend(enum.StrEnum):
    """Supported serving backends for the Automated DM agents."""

    DEMO = "demo"
    GEMINI_API = "gemini_api"
    VERTEX_AI = "vertex_ai"


def _extract_system_instruction(llm_request: llm_request_lib.LlmRequest) -> str:
    """Flattens system_instruction from LlmRequest.config into a single string."""
    config = llm_request.config
    if config is None or config.system_instruction is None:
        return ""
    raw = config.system_instruction
    if isinstance(raw, str):
        return raw
    if isinstance(raw, types.Content):
        return "\n".join(part.text for part in (raw.parts or ()) if part.text)
    if isinstance(raw, Sequence):
        chunks: list[str] = []
        for item in raw:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, types.Part) and item.text:
                chunks.append(item.text)
        return "\n".join(chunks)
    return str(raw)


def _current_turn_tool_responses(
    contents: Sequence[types.Content],
) -> list[tuple[str, str, dict[str, Any]]]:
    """Returns (call_id, tool_name, response_dict) tuples in the active turn."""
    collected: list[tuple[str, str, dict[str, Any]]] = []
    for content in reversed(contents):
        parts = content.parts or ()
        has_fn_response = any(p.function_response is not None for p in parts)
        has_fn_call = any(p.function_call is not None for p in parts)
        if content.role == "user" and not has_fn_response and not has_fn_call:
            break
        for part in reversed(parts):
            if part.function_response is not None:
                collected.append(
                    (
                        part.function_response.id or "",
                        part.function_response.name or "",
                        dict(part.function_response.response or {}),
                    )
                )
    collected.reverse()
    return collected


def _latest_user_text(contents: Sequence[types.Content]) -> str:
    """Returns the most recent user-authored plain text prompt."""
    for content in reversed(contents):
        if content.role != "user":
            continue
        texts = [
            part.text
            for part in (content.parts or ())
            if part.text and part.function_response is None
        ]
        if texts:
            return "\n".join(texts).strip()
    return ""


def _tool_call_response(
    tool_name: str,
    args: dict[str, Any],
    call_id: str,
) -> llm_response_lib.LlmResponse:
    """Builds a synthetic model LlmResponse requesting a single ADK tool call."""
    return llm_response_lib.LlmResponse(
        content=types.Content(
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
    )


def _text_response(text: str) -> llm_response_lib.LlmResponse:
    """Builds a synthetic model LlmResponse returning plain text or JSON."""
    return llm_response_lib.LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part(text=text)],
        )
    )


class SyntheticDemoLlm(base_llm.BaseLlm):
    """Deterministic offline ADK BaseLlm for running the toy demo without API keys.

    Inspects the active agent's system instruction and tool-call history to
    emit realistic, strictly synthetic tool calls and responses for every agent
    role in the Automated Dungeon Master workflows.
    """

    model: str = DEFAULT_DEMO_MODEL

    @override
    async def generate_content_async(
        self,
        llm_request: llm_request_lib.LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[llm_response_lib.LlmResponse, None]:
        del stream
        instruction = _extract_system_instruction(llm_request)
        tool_responses = _current_turn_tool_responses(llm_request.contents)
        called_ids = {call_id for call_id, _, _ in tool_responses if call_id}
        called = {name for _, name, _ in tool_responses}
        available = set(llm_request.tools_dict)

        if "Campaign Architect (Worldbuilder)" in instruction:
            yield self._handle_worldbuilder(called_ids, available)
            return

        if "Encounter Architect" in instruction:
            yield self._handle_encounter_architect(
                called, available, tool_responses
            )
            return

        if "Lead Adventure Module & Session Author" in instruction:
            yield self._handle_session_author(instruction)
            return

        if "Campaign Continuity Editor" in instruction:
            yield self._handle_continuity_reviewer()
            return

        if "Campaign Lorekeeper & Continuity Updater" in instruction:
            yield self._handle_lorekeeper(instruction, called, available)
            return

        if "Campaign Chronicler" in instruction:
            yield self._handle_recap_formatter()
            return

        yield self._handle_coordinator(
            _latest_user_text(llm_request.contents),
            called,
            available,
            tool_responses,
        )

    def _handle_worldbuilder(
        self, called_ids: set[str], available: set[str]
    ) -> llm_response_lib.LlmResponse:
        steps: list[tuple[str, dict[str, Any], str]] = [
            (
                "upsert_location",
                {
                    "name": "Saltmere Harbor",
                    "region": "The Saltmere Reach",
                    "location_type": "settlement",
                    "description": (
                        "A fog-bound fishing port built beside salt-crusted sea arches."
                    ),
                    "atmosphere": (
                        "Ringing buoy bells, wet pine tar, and lantern reflections."
                    ),
                    "set_as_current": True,
                },
                "demo_wb_loc_1",
            ),
            (
                "upsert_location",
                {
                    "name": "Sunken Beacon Shoals",
                    "region": "The Saltmere Reach",
                    "location_type": "dungeon",
                    "description": (
                        "Half-submerged tidal caves beneath a ruined limestone lighthouse."
                    ),
                    "connected_location_ids": ["saltmere_harbor"],
                },
                "demo_wb_loc_2",
            ),
            (
                "upsert_faction",
                {
                    "name": "Drowned Choir",
                    "summary": (
                        "Sea-cultists salvaging old lighthouse lenses for a tidal ritual."
                    ),
                    "goal": "Reignite the abyssal beacon at the next spring tide.",
                    "clock_name": "Beacon Awakening",
                    "clock_progress": 1,
                    "clock_max": 6,
                    "disposition_to_party": "hostile",
                },
                "demo_wb_fac_1",
            ),
            (
                "upsert_npc",
                {
                    "name": "Harbormaster Corin",
                    "role": "Port Warden",
                    "location_id": "saltmere_harbor",
                    "faction_id": "drowned_choir",
                    "attitude": "suspicious",
                    "motivation": "Keep smuggling lanes quiet until his ledger is safe.",
                    "secret": "He unknowingly sold salvage charts to a cult envoy.",
                    "voice_cue": "Clipped, weathered baritone; taps a brass compass.",
                    "stat_block_ref": "guard",
                },
                "demo_wb_npc_1",
            ),
            (
                "upsert_quest",
                {
                    "title": "Lanterns of the Tide",
                    "summary": (
                        "Investigate missing buoy lanterns and uncover who is "
                        "guiding ships toward the shoals."
                    ),
                    "status": "active",
                    "patron_npc_id": "harbormaster_corin",
                    "location_id": "sunken_beacon_shoals",
                    "faction_id": "drowned_choir",
                    "stakes": (
                        "If ignored, the Drowned Choir finishes the Beacon Awakening clock."
                    ),
                    "milestones": [
                        "Inspect the customs house manifest",
                        "Explore the sea caves at low tide",
                    ],
                    "reward_summary": "150 gp harbor bounty and salvage rights",
                },
                "demo_wb_quest_1",
            ),
            (
                "add_secret_or_clue",
                {
                    "clue": (
                        "The tidal sea cave beneath the ruined lighthouse is "
                        "only passable during the two hours before midnight low tide."
                    )
                },
                "demo_wb_clue_1",
            ),
            ("audit_campaign_continuity", {}, "demo_wb_audit"),
        ]
        for tool_name, args, call_id in steps:
            if tool_name in available and call_id not in called_ids:
                return _tool_call_response(tool_name, args, call_id)
        return _text_response(
            "Bootstrapped the synthetic **Saltmere Reach** starter Campaign Bible "
            "with Saltmere Harbor, Sunken Beacon Shoals, the Drowned Choir faction "
            "clock (1/6), Harbormaster Corin, and the active quest *Lanterns of the Tide*."
        )

    def _handle_encounter_architect(
        self,
        called: set[str],
        available: set[str],
        tool_responses: list[tuple[str, str, dict[str, Any]]],
    ) -> llm_response_lib.LlmResponse:
        if (
            "evaluate_encounter_difficulty" in available
            and "evaluate_encounter_difficulty" not in called
        ):
            return _tool_call_response(
                "evaluate_encounter_difficulty",
                {"monsters_spec": "goblin:4,bugbear:1"},
                "demo_enc_eval",
            )
        if (
            "generate_treasure_award" in available
            and "generate_treasure_award" not in called
        ):
            return _tool_call_response(
                "generate_treasure_award",
                {"challenge_rating": "2", "is_hoard": True},
                "demo_enc_loot",
            )

        eval_payload = next(
            (
                payload
                for _, name, payload in tool_responses
                if name == "evaluate_encounter_difficulty"
            ),
            {},
        )
        difficulty = str(eval_payload.get("difficulty", "medium")).upper()
        adjusted_xp = eval_payload.get("adjusted_xp", 800)
        return _text_response(
            "## Encounter & Mechanics Packet (Synthetic Demo)\n"
            f"- **Sea-Cave Skirmish**: 4x Goblin (CR 1/4, AC 15, 7 HP) + "
            f"1x Bugbear (CR 1, AC 16, 27 HP) — **{difficulty}** "
            f"({adjusted_xp} adjusted XP).\n"
            "- **Terrain**: Slippery tide pools (difficult terrain), elevated "
            "smuggler catwalk (half cover).\n"
            "- **Non-Combat Option**: Persuasion or Deception DC 15 to pose as "
            "harbor buyers.\n"
            "- **Treasure**: CR 2 hoard parcel (coins, 10 gp quartz gems, and "
            "1 Potion of Healing)."
        )

    def _handle_session_author(
        self, instruction: str
    ) -> llm_response_lib.LlmResponse:
        revision_note = (
            "\n*(Revised in response to continuity editor feedback.)*\n"
            if "Blocking continuity issues" in instruction
            else ""
        )
        return _text_response(
            "# Session 1: Lanterns of the Tide\n"
            f"{revision_note}\n"
            "## Session Overview & Strong Start\n"
            "A dense coastal fog rolls into Saltmere Harbor as a merchant skiff "
            "runs aground near the reef—its crew swearing a green beacon called "
            "them off course.\n\n"
            "## Secrets & Clues\n"
            "- The sea cave under the ruined lighthouse opens only at low tide.\n"
            "- Smuggler crates stamped with a cracked-bell sigil belong to the "
            "Drowned Choir.\n"
            "- Harbormaster Corin's missing salvage chart marks a back entrance.\n\n"
            "## Scenes & Locations\n"
            "### Scene 1: Saltmere Customs Quay\n"
            "> Salt spray stings your cheeks as brass buoy bells clang unevenly "
            "through the mist.\n\n"
            "- **Investigation DC 15**: Spot altered cargo manifests.\n\n"
            "### Scene 2: Sunken Beacon Sea Cave\n"
            "> Green phosphor flickers across wet limestone pillars above the "
            "receding tide.\n\n"
            "- **Stealth DC 13**: Bypass the goblin lookouts along the ledge.\n\n"
            "## Key NPCs in This Session\n"
            "- **Harbormaster Corin** (`harbormaster_corin`): Suspicious, wants "
            "discreet help before harbor inspectors arrive.\n\n"
            "## Balanced 5e Encounters\n"
            "- **Tide-Pool Ambush**: 4x Goblin + 1x Bugbear (verified via "
            "deterministic 5e XP math).\n\n"
            "## Treasure & Milestone Rewards\n"
            "- Salvaged coins, quartz gemstones, and 1 Potion of Healing.\n\n"
            "## Off-Screen Faction Pressure & Pacing Notes\n"
            "- Watch the Drowned Choir's **Beacon Awakening** clock if the party "
            "delays past midnight low tide."
        )

    def _handle_continuity_reviewer(self) -> llm_response_lib.LlmResponse:
        verdict = campaign_models.ContinuityAuditVerdict(
            passed=True,
            confirmed_anchors=[
                "Saltmere Harbor starting location matches Campaign Bible",
                "Harbormaster Corin is alive and portrayed with suspicious attitude",
            ],
            warnings=[
                "Remind the table of the rising tide timer in Scene 2."
            ],
            clocks_to_watch=["Drowned Choir — Beacon Awakening (1/6)"],
        )
        return _text_response(verdict.model_dump_json())

    def _handle_lorekeeper(
        self,
        instruction: str,
        called: set[str],
        available: set[str],
    ) -> llm_response_lib.LlmResponse:
        if (
            "drowned_choir" in instruction
            and "advance_faction_clock" in available
            and "advance_faction_clock" not in called
        ):
            return _tool_call_response(
                "advance_faction_clock",
                {
                    "faction_id": "drowned_choir",
                    "delta": 1,
                    "reason": "Off-screen preparations continued after the session.",
                },
                "demo_lk_clock",
            )
        if (
            "record_world_event" in available
            and "record_world_event" not in called
        ):
            return _tool_call_response(
                "record_world_event",
                {
                    "title": "Harbor Investigation Completed",
                    "summary": (
                        "The party followed clues from the session notes and "
                        "shifted local faction dynamics."
                    ),
                },
                "demo_lk_event",
            )
        return _text_response(
            "- Recorded canonical post-session world event.\n"
            "- Updated active faction clock where applicable."
        )

    def _handle_recap_formatter(self) -> llm_response_lib.LlmResponse:
        recap = campaign_models.StructuredRecap(
            episode_title="Echoes Beneath the Fogbell",
            player_recap=(
                "The party braved the fog-choked harbor and uncovered hard proof "
                "that someone has been luring ships onto the shoals. After "
                "securing key evidence from the docks, the adventurers set their "
                "sights on the tidal sea caves before the next high water."
            ),
            dm_continuity_notes=(
                "Synthetic demo recap persisted; timeline and faction clock state "
                "synced cleanly."
            ),
            off_screen_updates=[
                "Rival harbor factions tightened watch around the lighthouse shoals."
            ],
            hooks_for_next_session=[
                "Reach the Sunken Beacon before spring low tide closes",
                "Confront the smuggler intermediary named in the dock manifest",
            ],
        )
        return _text_response(recap.model_dump_json())

    def _handle_coordinator(
        self,
        user_text: str,
        called: set[str],
        available: set[str],
        tool_responses: list[tuple[str, str, dict[str, Any]]],
    ) -> llm_response_lib.LlmResponse:
        lower = user_text.lower()
        if "roll" in lower and "roll_dice" in available and "roll_dice" not in called:
            return _tool_call_response(
                "roll_dice",
                {"expression": "1d20+5", "mode": "normal"},
                "demo_chat_roll",
            )
        if "roll_dice" in called:
            roll_payload = next(
                (
                    payload
                    for _, name, payload in tool_responses
                    if name == "roll_dice"
                ),
                {},
            )
            return _text_response(
                f"[Demo DM] Rolled `{roll_payload.get('expression', '1d20+5')}` -> "
                f"**{roll_payload.get('total')}** "
                f"(rolls={roll_payload.get('rolls')}, mod={roll_payload.get('modifier')})."
            )
        if (
            "get_campaign_brief" in available
            and "get_campaign_brief" not in called
        ):
            return _tool_call_response(
                "get_campaign_brief", {}, "demo_chat_brief"
            )
        return _text_response(
            "[Demo DM] Grounded in your Campaign Bible. For quick table checks, "
            "use DC 10 (Easy), DC 15 (Medium), or DC 20 (Hard), or ask me to "
            '"roll" dice! Switch to `--backend gemini_api` with `GOOGLE_API_KEY` '
            "for live Gemini responses."
        )


def validate_backend_env(
    backend: ModelBackend,
    *,
    secret_provider: secrets_manager.SecretProvider | None = None,
) -> None:
    """Validates required credentials or Secret Manager config for live backends.

    Raises:
        RuntimeError: If required credentials/env vars for the chosen backend
            are missing.
    """
    if backend == ModelBackend.DEMO:
        return
    if backend == ModelBackend.GEMINI_API:
        resolved_key = secrets_manager.resolve_gemini_api_key(
            secret_provider=secret_provider
        )
        # Export resolved Secret Manager key into process env so ADK's native
        # google-genai client picks it up without logging or persisting it.
        if not os.environ.get("GOOGLE_API_KEY", "").strip():
            os.environ["GOOGLE_API_KEY"] = resolved_key
        return
    if backend == ModelBackend.VERTEX_AI:
        missing = [
            var
            for var in ("GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION")
            if not os.environ.get(var, "").strip()
        ]
        if missing:
            raise RuntimeError(
                f"Missing required Vertex AI env var(s): {', '.join(missing)}. "
                "Also set GOOGLE_GENAI_USE_VERTEXAI=TRUE, or use --backend demo."
            )


def build_model(
    *,
    model_name: str = DEFAULT_GEMINI_MODEL,
    backend: ModelBackend = ModelBackend.DEMO,
    validate_env: bool = True,
    secret_provider: secrets_manager.SecretProvider | None = None,
) -> base_llm.BaseLlm | str:
    """Constructs an ADK-compatible model handle for the selected backend.

    Args:
        model_name: Public Gemini model ID (ignored when backend is DEMO unless
            used as the synthetic model label).
        backend: Serving backend ('demo', 'gemini_api', or 'vertex_ai').
        validate_env: If True, resolves/validates credentials via Secret Manager
            or environment variables for live API backends.
        secret_provider: Optional custom ``SecretProvider`` for Secret Manager
            injection or testing.

    Returns:
        SyntheticDemoLlm for DEMO, or cleaned Gemini model ID string for native
        ADK Gemini API / Vertex AI routing.
    """
    cleaned = model_name.strip()
    if not cleaned:
        raise ValueError(f"model_name must not be empty, got {model_name!r}.")

    logger.info("Configuring DM model %r on backend=%s", cleaned, backend.value)
    if backend == ModelBackend.DEMO:
        return SyntheticDemoLlm(model=cleaned)

    if validate_env:
        validate_backend_env(backend, secret_provider=secret_provider)
    return cleaned
