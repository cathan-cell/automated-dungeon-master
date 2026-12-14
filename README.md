# Automated Dungeon Master (5e Compatible / ADK Toy Demo)

A standalone, synthetic Python multi-agent demo built with **Google Agent Development Kit (`google-adk`)** and a **deterministic 5e-compatible (SRD 5.1) mechanics engine**. It demonstrates multi-agent workflow orchestration, tool calling, continuity revision loops, structured outputs, and persistent Markdown Campaign Bible exports.

> **Zero-credential offline demo included:** The CLI defaults to `--backend demo`, a deterministic local synthetic `BaseLlm` that exercises every workflow, tool call, and Pydantic schema without any API key or cloud account.

## Architecture

### Prep-to-Recap Multi-Agent Loop

1. **Campaign Bootstrap (`dm-cli init --generate`)**
   - `load_campaign_context` -> **`worldbuilder`** -> `finalize_campaign_bible`
   - Populates factions with progress clocks, locations, NPCs, quests, and clues in `campaign.json` and exports an Obsidian-friendly Markdown vault under `bible/`.
2. **Session Prep (`dm-cli prep`)**
   - `load_campaign_context` -> **`encounter_architect`** -> **`session_author`** -> `refresh_brief_and_audit` -> **`continuity_reviewer`** (`ContinuityAuditVerdict`) -> `evaluate_continuity_gate` (routes back to `session_author` up to `--max-revisions` times on blocking lore issues) -> `persist_session_prep`
   - Verifies combat math deterministically with SRD 5.1 monster stats, XP budgets, multipliers, and custom CR balance checks.
   - Writes `sessions/session_NNN.md` plus a JSONL execution trace in `traces/`.
3. **Post-Session Recap & World Evolution (`dm-cli recap`)**
   - `load_campaign_context` -> **`lorekeeper`** -> `refresh_brief_and_audit` -> **`recap_formatter`** (`StructuredRecap`) -> `persist_session_recap`
   - Saves a pre-run snapshot in `history/` (reversible via `dm-cli rollback`), mutates `campaign.json` atomically, renders `sessions/session_NNN_recap.md`, and prints the Campaign Bible diff.
4. **Interactive DM Co-Pilot (`dm-cli chat`)**
   - Multi-turn REPL backed by `dm_coordinator` with specialist sub-agent delegation and deterministic tools.

## Installation

Requires **Python 3.11+**.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Backends & Credentials

| Backend (`--backend`) | Required Environment Variables | Notes |
| :--- | :--- | :--- |
| `demo` *(default)* | None | Offline deterministic synthetic model (`SyntheticDemoLlm`). Ideal for local testing and CI. |
| `gemini_api` | `GOOGLE_API_KEY` | Uses public Gemini Developer API (set `GOOGLE_GENAI_USE_VERTEXAI=FALSE`). |
| `vertex_ai` | `GOOGLE_GENAI_USE_VERTEXAI=TRUE`, `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION` | Uses Google Cloud Vertex AI with Application Default Credentials (`gcloud auth application-default login`). |

See [`.env.example`](.env.example) for a template. Never commit a real `.env` file.

## Quickstart (Offline Synthetic Demo — No API Key Required)

```bash
# 1. Initialize and bootstrap a synthetic campaign
dm-cli init \
  --campaign-dir ./campaigns/shattered_coast \
  --title "Shattered Coast Chronicles" \
  --setting-name "The Saltmere Reach" \
  --premise "Smugglers and sea-cultists race for a sunken lighthouse relic." \
  --party-size 4 \
  --party-level 3 \
  --generate \
  --verbose

# 2. Preview next session prep without modifying files (--dry-run)
dm-cli prep \
  --campaign-dir ./campaigns/shattered_coast \
  --focus "The party investigates the smugglers' sea cave at low tide." \
  --dry-run \
  --verbose

# 3. Ingest post-session notes and evolve faction clocks
dm-cli recap \
  --campaign-dir ./campaigns/shattered_coast \
  --notes "Party rescued Harbormaster Corin; Drowned Choir ritual unchecked." \
  --xp-awarded 450 \
  --loot "Brass Astrolabe of Tides,2x Potion of Healing"

# 4. Roll back the latest Campaign Bible mutation if needed
dm-cli rollback --campaign-dir ./campaigns/shattered_coast

# 5. Run deterministic 5e encounter math offline
dm-cli encounter \
  --party-levels 3,3,3,3 \
  --monsters goblin:4,bugbear:1

# 6. Launch interactive synthetic DM chat REPL
dm-cli chat --campaign-dir ./campaigns/shattered_coast
```

To run with a live Gemini model instead of the synthetic demo backend:

```bash
export GOOGLE_API_KEY="your-api-key"
dm-cli prep \
  --campaign-dir ./campaigns/shattered_coast \
  --backend gemini_api \
  --model gemini-2.5-flash \
  --dry-run
```

## Running Tests

```bash
pytest -v
# or with stdlib unittest:
python -m unittest discover -s tests -v
```

## Project Layout

```text
automated_dungeon_master_public/
├── .env.example
├── .github/workflows/ci.yml
├── .gitignore
├── LICENSE
├── NOTICE
├── README.md
├── pyproject.toml
├── src/automated_dungeon_master/
│   ├── __init__.py
│   ├── __main__.py
│   ├── campaign_models.py
│   ├── campaign_store.py
│   ├── dm_agents.py
│   ├── dm_cli.py
│   ├── dm_tools.py
│   ├── dnd5e_rules.py
│   └── llm_factory.py
└── tests/
    ├── test_campaign_store.py
    ├── test_dm_agents.py
    ├── test_dm_cli.py
    ├── test_dm_tools.py
    ├── test_dnd5e_rules.py
    └── test_llm_factory.py
```

## License & SRD 5.1 Attribution

Code is licensed under the Apache License 2.0 (see [`LICENSE`](LICENSE)).

This work includes material taken from the System Reference Document 5.1 ("SRD 5.1") by Wizards of the Coast LLC and available at https://dnd.wizards.com/resources/systems-reference-document. The SRD 5.1 is licensed under the Creative Commons Attribution 4.0 International License available at https://creativecommons.org/licenses/by/4.0/legalcode.
