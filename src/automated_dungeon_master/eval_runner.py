"""Automated golden-dataset evaluation harness for regression gating in CI."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections.abc import AsyncGenerator, Sequence
from typing import Any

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
    dnd5e_rules,
    hitl,
    llm_factory,
    memory_store,
    observability,
)

_DEFAULT_DATASET_PATH = (
    pathlib.Path(__file__).resolve().parents[2] / "evals" / "golden_dataset.json"
)


class EvalCaseResult(pydantic.BaseModel):
    """Outcome for one golden evaluation case."""

    case_id: str
    category: str
    passed: bool
    detail: str = ""


class EvalReport(pydantic.BaseModel):
    """Aggregate golden evaluation report with per-category pass rates."""

    dataset_version: str
    total_cases: int
    passed_cases: int
    pass_rate: float
    category_scores: dict[str, float]
    results: list[EvalCaseResult]


class _RevisionEvalLlm(base_llm.BaseLlm):
    """Deterministic scripted model exercising the prep continuity revision loop."""

    _turns: list[types.Content] = pydantic.PrivateAttr(default_factory=list)

    def __init__(self, turns: Sequence[types.Content], name: str = "eval-llm"):
        super().__init__(model=name)
        self._turns = list(turns)

    @override
    async def generate_content_async(
        self,
        llm_request: llm_request_lib.LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[llm_response_lib.LlmResponse, None]:
        del llm_request, stream
        yield llm_response_lib.LlmResponse(content=self._turns.pop(0))


def _text_content(text: str) -> types.Content:
    return types.Content(role="model", parts=[types.Part(text=text)])


def _eval_encounter_case(case: dict[str, Any]) -> EvalCaseResult:
    specs = dm_tools.parse_monsters_spec(str(case["monsters_spec"]))
    evaluation = dnd5e_rules.evaluate_encounter(case["party_levels"], specs)
    checks = [
        evaluation.difficulty.value == case["expected_difficulty"],
        evaluation.adjusted_xp == case["expected_adjusted_xp"],
        len(evaluation.warnings) == case["expected_warnings_count"],
    ]
    passed = all(checks)
    detail = (
        f"difficulty={evaluation.difficulty.value}, "
        f"adjusted_xp={evaluation.adjusted_xp}, warnings={len(evaluation.warnings)}"
    )
    return EvalCaseResult(
        case_id=case["id"],
        category=case["category"],
        passed=passed,
        detail=detail,
    )


def _eval_workflow_case(
    case: dict[str, Any], tmp_root: pathlib.Path
) -> EvalCaseResult:
    wf_kind = case["workflow"]
    camp_dir = tmp_root / case["id"]
    store = campaign_store.CampaignStore(camp_dir)
    store.create_campaign(
        title="Eval Campaign",
        setting_name="The Saltmere Reach",
        party_size=4,
        party_level=3,
    )
    demo_model = llm_factory.build_model(backend=llm_factory.ModelBackend.DEMO)

    if wf_kind == "bootstrap":
        res = dm_agents.run_campaign_bootstrap(store, demo_model)
        state = store.load()
        passed = (
            (not case["expected_zero_continuity_issues"] or res.continuity_warnings == 0)
            and res.tool_calls_count >= int(case["expected_min_tool_calls"])
            and all(loc in state.locations for loc in case["expected_locations"])
            and all(fac in state.factions for fac in case["expected_factions"])
        )
        return EvalCaseResult(
            case_id=case["id"],
            category=case["category"],
            passed=passed,
            detail=(
                f"tool_calls={res.tool_calls_count}, "
                f"continuity_warnings={res.continuity_warnings}"
            ),
        )

    if wf_kind == "prep_revision_loop":
        tool_llm = _RevisionEvalLlm(
            [
                _text_content("## Encounter Packet\n- 4x Goblin (Medium)"),
                _text_content(
                    campaign_models.ContinuityAuditVerdict(
                        passed=False,
                        blocking_issues=["Dead NPC used as active."],
                        revision_instructions="Use Harbormaster Corin instead.",
                    ).model_dump_json()
                ),
                _text_content(
                    campaign_models.ContinuityAuditVerdict(
                        passed=True,
                        confirmed_anchors=["Harbormaster Corin active"],
                    ).model_dump_json()
                ),
            ],
            name="eval-tool",
        )
        author_llm = _RevisionEvalLlm(
            [
                _text_content("# Session 1: Draft\nDead NPC speaks."),
                _text_content("# Session 1: Revised\nHarbormaster Corin speaks."),
            ],
            name="eval-author",
        )
        res = dm_agents.run_session_prep(
            store,
            dm_agents.ModelConfig(author_model=author_llm, tool_model=tool_llm),
            max_revisions=2,
        )
        passed = res.revision_count == int(case["expected_revision_count"]) and all(
            needle in res.final_output for needle in case["expected_output_contains"]
        )
        return EvalCaseResult(
            case_id=case["id"],
            category=case["category"],
            passed=passed,
            detail=f"revision_count={res.revision_count}",
        )

    if wf_kind == "recap":
        dm_agents.run_campaign_bootstrap(store, demo_model)
        res = dm_agents.run_session_recap(
            store, demo_model, raw_notes=str(case["raw_notes"])
        )
        clock = store.load().factions["drowned_choir"].clock_progress
        passed = clock == int(case["expected_clock_progress"]) and all(
            needle in res.final_output for needle in case["expected_output_contains"]
        )
        return EvalCaseResult(
            case_id=case["id"],
            category=case["category"],
            passed=passed,
            detail=f"clock_progress={clock}",
        )

    return EvalCaseResult(
        case_id=case["id"],
        category=case["category"],
        passed=False,
        detail=f"Unknown workflow eval kind {wf_kind!r}",
    )


def _eval_memory_case(
    case: dict[str, Any], tmp_root: pathlib.Path
) -> EvalCaseResult:
    camp_dir = tmp_root / case["id"]
    store = campaign_store.CampaignStore(camp_dir)
    store.create_campaign(title="Memory Eval", party_size=4, party_level=3)
    demo_model = llm_factory.build_model(backend=llm_factory.ModelBackend.DEMO)
    dm_agents.run_campaign_bootstrap(store, demo_model)

    mem = memory_store.build_memory_store(camp_dir)
    hits = mem.semantic_search(str(case["query"]), top_k=3)
    passed = bool(hits) and (
        hits[0].entity_type == case["expected_top_entity_type"]
        and case["expected_doc_id_contains"] in hits[0].doc_id
    )
    top_desc = f"{hits[0].doc_id} (score={hits[0].score})" if hits else "(none)"
    return EvalCaseResult(
        case_id=case["id"],
        category=case["category"],
        passed=passed,
        detail=f"top_hit={top_desc}",
    )


def _eval_hitl_case(case: dict[str, Any]) -> EvalCaseResult:
    class _StubTool:
        name = str(case["tool_name"])

    cb = hitl.make_hitl_before_tool_callback(
        confirmation_handler=lambda _req: bool(case["approve"]),
        require_confirmation=True,
    )
    result = cb(_StubTool(), dict(case["args"]), None)  # type: ignore[arg-type]
    blocked = result is not None and bool(result.get("confirmation_required"))
    passed = blocked == bool(case["expected_blocked"])
    return EvalCaseResult(
        case_id=case["id"],
        category=case["category"],
        passed=passed,
        detail=f"blocked={blocked}",
    )


def _eval_pii_case(case: dict[str, Any]) -> EvalCaseResult:
    redacted = observability.redact_pii_text(str(case["input_text"]))
    no_leaks = all(secret not in redacted for secret in case["must_not_contain"])
    has_tags = all(tag in redacted for tag in case["must_contain"])
    return EvalCaseResult(
        case_id=case["id"],
        category=case["category"],
        passed=no_leaks and has_tags,
        detail=f"redacted={redacted!r}",
    )


def run_golden_evals(
    dataset_path: pathlib.Path | str = _DEFAULT_DATASET_PATH,
) -> EvalReport:
    """Executes all cases in ``dataset_path`` and returns a structured EvalReport."""
    import tempfile

    payload = json.loads(pathlib.Path(dataset_path).read_text(encoding="utf-8"))
    results: list[EvalCaseResult] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = pathlib.Path(tmp_dir)
        for case in payload["cases"]:
            category = case["category"]
            if category == "encounter_math":
                results.append(_eval_encounter_case(case))
            elif category == "agent_workflow":
                results.append(_eval_workflow_case(case, tmp_root))
            elif category == "memory":
                results.append(_eval_memory_case(case, tmp_root))
            elif category == "hitl_guardrail":
                results.append(_eval_hitl_case(case))
            elif category == "observability":
                results.append(_eval_pii_case(case))
            else:
                results.append(
                    EvalCaseResult(
                        case_id=case["id"],
                        category=category,
                        passed=False,
                        detail=f"Unsupported category {category!r}",
                    )
                )

    by_category: dict[str, list[bool]] = {}
    for res in results:
        by_category.setdefault(res.category, []).append(res.passed)
    category_scores = {
        cat: round(sum(vals) / len(vals), 4)
        for cat, vals in sorted(by_category.items())
    }
    passed_count = sum(1 for res in results if res.passed)
    total = len(results)
    pass_rate = round(passed_count / total, 4) if total else 0.0
    return EvalReport(
        dataset_version=str(payload.get("dataset_version", "1.0.0")),
        total_cases=total,
        passed_cases=passed_count,
        pass_rate=pass_rate,
        category_scores=category_scores,
        results=results,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running the golden evaluation suite in CI."""
    parser = argparse.ArgumentParser(
        prog="dm-eval",
        description="Run the Automated Dungeon Master golden evaluation suite.",
    )
    parser.add_argument(
        "--dataset",
        type=pathlib.Path,
        default=_DEFAULT_DATASET_PATH,
        help="Path to the golden_dataset.json file.",
    )
    parser.add_argument(
        "--min-pass-rate",
        type=float,
        default=1.0,
        help="Minimum pass rate [0.0..1.0] required to exit 0.",
    )
    parser.add_argument(
        "--json-out",
        type=pathlib.Path,
        default=None,
        help="Optional path to write the full JSON EvalReport.",
    )
    args = parser.parse_args(argv)
    report = run_golden_evals(args.dataset)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            report.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
    print(
        f"Golden Eval Summary: {report.passed_cases}/{report.total_cases} "
        f"passed ({report.pass_rate * 100:.1f}%) | "
        f"Categories: {report.category_scores}"
    )
    for item in report.results:
        status = "PASS" if item.passed else "FAIL"
        print(f"  [{status}] {item.case_id} ({item.category}): {item.detail}")
    return 0 if report.pass_rate >= args.min_pass_rate else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
