from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from src.config import get_settings
from src.llm import LLMClient
from src.retriever import ABLATION_PRESETS, BrewOpsRetriever, RetrievedChunk

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def load_golden_set(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def is_chunk_relevant(chunk: RetrievedChunk, case: dict[str, Any]) -> bool:
    """A chunk counts as a relevant evidence hit if it matches expected model/doc AND evidence keyword."""
    expected_models = set(case.get("expected_models", []))
    expected_docs = set(case.get("expected_doc_ids", []))
    keywords = [k.lower() for k in case.get("expected_keywords", [])]

    model_ok = (not expected_models) or (chunk.model_id in expected_models)
    doc_ok = (not expected_docs) or (chunk.doc_id in expected_docs)
    if not (model_ok and doc_ok):
        return False

    if not keywords:
        return True

    haystack = f"{chunk.raw_text} {' '.join(chunk.part_numbers)}".lower()
    return any(kw in haystack for kw in keywords)


def compute_metrics_for_case(
    results: list[RetrievedChunk],
    abstained: bool,
    case: dict[str, Any],
) -> dict[str, Any]:
    """Compute Hit@5, Reciprocal Rank@5, wrong-model rate, and abstention correctness."""
    if case.get("expect_abstention", False):
        return {
            "is_oos": True,
            "abstention_correct": abstained,
            "hit_at_5": None,
            "rr_at_5": None,
            "wrong_model_ratio": None,
            "first_hit_rank": None,
        }

    if abstained or not results:
        return {
            "is_oos": False,
            "abstention_correct": None,
            "hit_at_5": 0.0,
            "rr_at_5": 0.0,
            "wrong_model_ratio": None,
            "first_hit_rank": None,
        }

    first_hit_rank: int | None = None
    for idx, ch in enumerate(results, start=1):
        if is_chunk_relevant(ch, case):
            first_hit_rank = idx
            break

    # Cross-model contamination: for queries targeting specific model(s), fraction of chunks from wrong model
    expected_models = set(case.get("expected_models", []))
    wrong_ratio: float | None = None
    if expected_models:
        wrong_count = sum(1 for ch in results if ch.model_id not in expected_models)
        wrong_ratio = wrong_count / len(results)

    return {
        "is_oos": False,
        "abstention_correct": None,
        "hit_at_5": 1.0 if first_hit_rank is not None else 0.0,
        "rr_at_5": (1.0 / first_hit_rank) if first_hit_rank is not None else 0.0,
        "wrong_model_ratio": wrong_ratio,
        "first_hit_rank": first_hit_rank,
    }


def run_ablation_benchmark() -> dict[str, Any]:
    settings = get_settings()
    golden = load_golden_set(settings.eval_golden_path)
    llm = LLMClient(settings)
    retriever = BrewOpsRetriever(settings=settings, llm=llm)

    summary_rows: list[dict[str, Any]] = []
    stage_case_details: dict[str, dict[str, dict[str, Any]]] = {}

    for preset_id, cfg in ABLATION_PRESETS.items():
        logger.info("Evaluating stage: %s (%d queries)...", cfg.name, len(golden))
        hits: list[float] = []
        rrs: list[float] = []
        part_hits: list[float] = []
        wrong_ratios: list[float] = []
        oos_correct: list[float] = []
        latencies: list[float] = []
        category_hits: dict[str, list[float]] = {}
        stage_case_details[preset_id] = {}

        for case in golden:
            trace = retriever.retrieve(case["query"], config=cfg)
            m = compute_metrics_for_case(trace.results, trace.abstained, case)
            latencies.append(trace.latency_ms)

            stage_case_details[preset_id][case["id"]] = {
                "hit": m["hit_at_5"],
                "first_hit_rank": m["first_hit_rank"],
                "wrong_model_ratio": m["wrong_model_ratio"],
                "abstained": trace.abstained,
                "abstention_correct": m["abstention_correct"],
                "top_models": [r.model_name for r in trace.results[:3]],
            }

            if m["is_oos"]:
                oos_correct.append(1.0 if m["abstention_correct"] else 0.0)
            else:
                hits.append(m["hit_at_5"])
                rrs.append(m["rr_at_5"])
                category_hits.setdefault(case["category"], []).append(m["hit_at_5"])
                if case["category"] == "exact_part_lookup":
                    part_hits.append(m["hit_at_5"])
                if m["wrong_model_ratio"] is not None:
                    wrong_ratios.append(m["wrong_model_ratio"])

        row = {
            "preset_id": preset_id,
            "stage": cfg.name,
            "hit_at_5": round(sum(hits) / max(len(hits), 1), 4),
            "mrr_at_5": round(sum(rrs) / max(len(rrs), 1), 4),
            "part_lookup_hit_at_5": round(sum(part_hits) / max(len(part_hits), 1), 4),
            "wrong_model_rate": round(sum(wrong_ratios) / max(len(wrong_ratios), 1), 4),
            "abstention_accuracy": round(sum(oos_correct) / max(len(oos_correct), 1), 4),
            "avg_latency_ms": round(sum(latencies) / max(len(latencies), 1), 1),
            "category_hit_at_5": {
                cat: round(sum(vals) / len(vals), 4) for cat, vals in category_hits.items()
            },
        }
        summary_rows.append(row)

    # Build per-query Naive vs Full comparison table for UI & README
    comparison_rows = []
    for case in golden:
        cid = case["id"]
        naive_c = stage_case_details["v1_naive_dense"][cid]
        full_c = stage_case_details["v5_full"][cid]
        if case.get("expect_abstention"):
            naive_status = "PASS (Refused)" if naive_c["abstention_correct"] else "FAIL (Hallucinated)"
            full_status = "PASS (Refused)" if full_c["abstention_correct"] else "FAIL (Hallucinated)"
        else:
            naive_status = f"HIT (#{naive_c['first_hit_rank']})" if naive_c["hit"] else "MISS"
            full_status = f"HIT (#{full_c['first_hit_rank']})" if full_c["hit"] else "MISS"
        comparison_rows.append(
            {
                "ID": cid,
                "Category": case["category"],
                "Query": case["query"],
                "Naive Dense": naive_status,
                "Full Pipeline": full_status,
            }
        )

    output = {
        "total_queries": len(golden),
        "in_scope_queries": sum(1 for c in golden if not c.get("expect_abstention")),
        "out_of_scope_queries": sum(1 for c in golden if c.get("expect_abstention")),
        "summary": summary_rows,
        "per_query_comparison": comparison_rows,
    }

    settings.eval_results_path.parent.mkdir(parents=True, exist_ok=True)
    settings.eval_results_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    retriever.client.close()

    # Print README-ready Markdown table
    print("\n### 5-Stage RAG Ablation Benchmark Results\n")
    print("| Pipeline Stage | Hit@5 | Part Lookup Hit@5 | MRR@5 | Wrong-Model Rate | Out-of-Scope Abstention | Avg Latency |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for r in summary_rows:
        print(
            f"| {r['stage']} | {r['hit_at_5']*100:.1f}% | {r['part_lookup_hit_at_5']*100:.1f}% | "
            f"{r['mrr_at_5']:.3f} | {r['wrong_model_rate']*100:.1f}% | "
            f"{r['abstention_accuracy']*100:.1f}% | {r['avg_latency_ms']:.0f} ms |"
        )
    print(f"\nSaved full results to {settings.eval_results_path}")
    return output


if __name__ == "__main__":
    run_ablation_benchmark()
