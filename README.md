# Automated Dungeon Master (5e Compatible / ADK Multi-Agent Demo)

A standalone, synthetic Python multi-agent demo built with **Google Agent Development Kit (`google-adk`)** and a **deterministic 5e-compatible (SRD 5.1) mechanics engine**. It demonstrates multi-agent workflow orchestration, strategic model routing, human-in-the-loop (HITL) guardrails, vector/Vertex AI semantic memory with async background consolidation, OpenTelemetry + `structlog` observability with PII redaction, Secret Manager integration, golden-dataset CI evaluations, and Terraform IaC.

> **Zero-credential offline demo included:** The CLI defaults to `--backend demo`, a deterministic local synthetic `BaseLlm` that exercises every workflow, tool call, HITL check, vector memory index, and Pydantic schema without any API key or cloud account.

## Architecture

### Multi-Agent Prep-to-Recap Loop

1. **Campaign Bootstrap (`dm-cli init --generate`)**
   - `load_campaign_context` -> **`worldbuilder`** -> `finalize_campaign_bible`
   - Populates factions with progress clocks, locations, NPCs, quests, and clues in `campaign.json`, exports an Obsidian-friendly Markdown vault under `bible/`, and asynchronously updates the vector memory store.
2. **Session Prep (`dm-cli prep`)**
   - `load_campaign_context` -> **`encounter_architect`** -> **`session_author`** -> `refresh_brief_and_audit` -> **`continuity_reviewer`** (`ContinuityAuditVerdict`) -> `evaluate_continuity_gate` (routes back to `session_author` up to `--max-revisions` times on blocking lore issues) -> `persist_session_prep`
   - Supports strategic per-role model routing (`--author-model` vs. `--tool-model`).
   - Verifies combat math deterministically with SRD 5.1 monster stats, XP budgets, multipliers, and custom CR balance checks.
3. **Post-Session Recap & World Evolution (`dm-cli recap`)**
   - `load_campaign_context` -> **`lorekeeper`** -> `refresh_brief_and_audit` -> **`recap_formatter`** (`StructuredRecap`) -> `persist_session_recap`
   - Saves a pre-run snapshot in `history/` (reversible via `dm-cli rollback`), mutates `campaign.json` atomically, renders `sessions/session_NNN_recap.md`, and asynchronously consolidates older session arcs into semantic memory.
4. **Interactive DM Co-Pilot (`dm-cli chat`) & Semantic Memory Search (`dm-cli search`)**
   - Multi-turn REPL backed by `dm_coordinator` with specialist sub-agent delegation, semantic memory retrieval (`semantic_search_memory`), and optional HITL confirmation prompts (`--require-confirmation`).

### Production Readiness Pillars

- **Tool & Interface Design:** Every ADK tool in `DmToolBundle` has complete Google-style parameter and return docstrings, explicit Pydantic v2 schemas, and structured recovery hints (`{"ok": False, "error": ..., "hint": ...}`).
- **Context & Semantic Memory (`memory_store.py`):**
  - Bounded campaign briefs (`max_recent_sessions` sliding window + `Earlier Campaign Arcs Summary` + `max_brief_chars` budget).
  - Pluggable `CampaignMemoryStore` supporting a persisted `LocalVectorMemoryStore` (dense cosine-similarity retrieval offline) and `VertexAiSearchMemoryStore` (Google Cloud Discovery Engine via `VERTEX_AI_SEARCH_DATASTORE_ID`).
  - `AsyncMemoryConsolidator`: non-blocking background `asyncio.Task` queue that re-indexes mutations and compacts older session records outside the active turn critical path.
- **Human-in-the-Loop Guardrails (`hitl.py`):**
  - ADK `before_tool_callback` hook (plus native ADK `FunctionTool(require_confirmation=...)` wrapper) guarding high-stakes mutations (marking NPCs dead/imprisoned/missing, shifting faction clocks by >= 2 segments, closing quests, or editing campaign metadata). Enable interactively with `--require-confirmation`.
- **Observability, OpenTelemetry & PII Redaction (`observability.py`):**
  - `structlog` structured JSON logging correlated with active OpenTelemetry `trace_id` / `span_id`.
  - OpenTelemetry spans across workflows, tool calls, and chat turns (`workflow.*`, `tool.call.*`, `chat.turn`).
  - Deterministic PII and credential scrubber redacting emails, phone numbers, SSNs, card numbers, IPs, bearer tokens, and API keys across logs, OTel span attributes, and JSONL traces.
- **Secrets Management (`secrets_manager.py`):**
  - `GcpSecretManagerProvider` resolves API keys from Google Cloud Secret Manager (`SECRET_MANAGER_PROJECT` + `GEMINI_API_KEY_SECRET_ID`) with in-memory TTL caching and local environment-variable fallback.
- **Golden Evaluation Suite & IaC (`evals/`, `infra/terraform/`, `Dockerfile`):**
  - Automated golden-dataset evaluation suite (`evals/golden_dataset.json`, `dm-eval`) gated in GitHub Actions CI.
  - Reference Terraform configuration (`infra/terraform/`) provisioning least-privilege IAM, Secret Manager, Vertex AI Search datastore, Cloud Trace/Logging roles, and a Cloud Run v2 Job — validated automatically in CI.

## Installation

Requires **Python 3.11+**.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
# Optional Google Cloud extras (Secret Manager + Vertex AI Search):
pip install -e ".[dev,gcp]"
```

## Backends & Credentials

| Backend (`--backend`) | Required Configuration | Notes |
| :--- | :--- | :--- |
| `demo` *(default)* | None | Offline deterministic synthetic model (`SyntheticDemoLlm`). Ideal for local testing and CI. |
| `gemini_api` | `GOOGLE_API_KEY` or `SECRET_MANAGER_PROJECT` + `GEMINI_API_KEY_SECRET_ID` | Public Gemini Developer API (resolves key from Secret Manager when configured). |
| `vertex_ai` | `GOOGLE_GENAI_USE_VERTEXAI=TRUE`, `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION` | Google Cloud Vertex AI using Application Default Credentials (`gcloud auth application-default login`). |

See [`.env.example`](.env.example) for a complete template. Never commit a real `.env` file.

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

# 2. Query semantic vector memory
dm-cli search \
  --campaign-dir ./campaigns/shattered_coast \
  --query "abyssal beacon ritual"

# 3. Preview next session prep with optional HITL confirmation enabled
dm-cli prep \
  --campaign-dir ./campaigns/shattered_coast \
  --focus "The party investigates the smugglers' sea cave at low tide." \
  --require-confirmation \
  --dry-run \
  --verbose

# 4. Ingest post-session notes and evolve faction clocks
dm-cli recap \
  --campaign-dir ./campaigns/shattered_coast \
  --notes "Party rescued Harbormaster Corin; Drowned Choir ritual unchecked." \
  --xp-awarded 450 \
  --loot "Brass Astrolabe of Tides,2x Potion of Healing"

# 5. Run deterministic 5e encounter math offline
dm-cli encounter \
  --party-levels 3,3,3,3 \
  --monsters goblin:4,bugbear:1

# 6. Run the golden evaluation suite
dm-eval --dataset evals/golden_dataset.json --min-pass-rate 1.0
```

## Running Tests, Linting & Evaluations

```bash
ruff check src tests
pytest -v
dm-eval --dataset evals/golden_dataset.json --min-pass-rate 1.0
```

## Project Layout

```text
automated_dungeon_master_public/
├── .env.example
├── .github/workflows/ci.yml
├── .gitignore
├── Dockerfile
├── LICENSE
├── NOTICE
├── README.md
├── pyproject.toml
├── evals/
│   └── golden_dataset.json
├── infra/terraform/
│   ├── README.md
│   ├── main.tf
│   ├── outputs.tf
│   └── variables.tf
├── src/automated_dungeon_master/
│   ├── __init__.py
│   ├── __main__.py
│   ├── campaign_models.py
│   ├── campaign_store.py
│   ├── dm_agents.py
│   ├── dm_cli.py
│   ├── dm_tools.py
│   ├── dnd5e_rules.py
│   ├── eval_runner.py
│   ├── hitl.py
│   ├── llm_factory.py
│   ├── memory_store.py
│   ├── observability.py
│   └── secrets_manager.py
└── tests/
    ├── test_campaign_store.py
    ├── test_dm_agents.py
    ├── test_dm_cli.py
    ├── test_dm_tools.py
    ├── test_dnd5e_rules.py
    ├── test_evals.py
    ├── test_hitl.py
    ├── test_llm_factory.py
    ├── test_memory_store.py
    ├── test_observability.py
    └── test_secrets_manager.py
```

## License & SRD 5.1 Attribution

Code is licensed under the Apache License 2.0 (see [`LICENSE`](LICENSE)).

This work includes material taken from the System Reference Document 5.1 ("SRD 5.1") by Wizards of the Coast LLC and available at https://dnd.wizards.com/resources/systems-reference-document. The SRD 5.1 is licensed under the Creative Commons Attribution 4.0 International License available at https://creativecommons.org/licenses/by/4.0/legalcode.
