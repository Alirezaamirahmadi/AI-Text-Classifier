"""Run three prompt variants against the same cached retrieval for 78 questions.

Run with the local OpenAI-compatible model server already started:
    python scripts/run_rag_stage13_prompt_comparison.py

This makes 234 model calls and may take a long time. Results are saved per
variant; no prompt is selected automatically.
"""
import json
import os
import sys
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from src.rag.answering import answer_question  # noqa: E402
from src.rag.evaluation_dataset import DATASET  # noqa: E402
from src.rag.generation import PROMPT_VARIANTS  # noqa: E402
from src.rag.retrieval import Retriever  # noqa: E402


class CachedRetriever:
    def __init__(self, chunks_by_question):
        self.chunks_by_question = chunks_by_question

    def retrieve(self, question, top_k=5):
        return self.chunks_by_question[question][:top_k]


def main():
    cases = DATASET["cases"]
    versions = [item.strip().upper() for item in os.getenv("RAG_PROMPT_VARIANTS", "A,B,C").split(",") if item.strip()]
    unknown_versions = sorted(set(versions) - set(PROMPT_VARIANTS))
    if not versions or unknown_versions:
        raise SystemExit(f"Invalid RAG_PROMPT_VARIANTS; available variants: {', '.join(PROMPT_VARIANTS)}")
    if not os.getenv("LLM_BASE_URL") and not os.getenv("OPENROUTER_API_KEY"):
        raise SystemExit("Set LLM_BASE_URL or OPENROUTER_API_KEY before running.")

    retriever = Retriever(index_dir="data/rag_index/strategy_800_150")
    cached = {c["question"]: retriever.retrieve(c["question"], top_k=5) for c in cases}
    expected = {c["id"]: set(c["expected_sources"]) for c in cases}
    git_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    ).stdout.strip()
    output = {
        "status": "running",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha or "not_available",
        "note": "git_sha is HEAD at run start; if the working tree has uncommitted changes, HEAD alone does not identify those changes.",
        "model": os.getenv("LLM_MODEL", "default"),
        "index": "data/rag_index/strategy_800_150",
        "dataset_cases": len(cases),
        "retrieval_cached_once_for_all_variants": True,
        "variants": {},
    }
    output_name = os.getenv("RAG_PROMPT_OUTPUT", "outputs/rag_stage13_prompt_comparison.json")
    out_path = Path(output_name)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(exist_ok=True)

    for version in versions:
        os.environ["RAG_PROMPT_VERSION"] = version
        fixed_retriever = CachedRetriever(cached)
        rows = []
        started = time.perf_counter()
        for case in cases:
            trace = {}
            case_started = time.perf_counter()
            try:
                result = answer_question(case["question"], fixed_retriever, top_k=5,
                                         max_context_chars=10000, trace=trace)
                row = {
                    "question_id": case["id"],
                    "expected_sources": case["expected_sources"],
                    "retrieved_sources": [x.get("source") for x in result["retrieved_chunks"]],
                    "final_context": trace.get("final_context"),
                    "raw_generation": trace.get("raw_generation"),
                    "final_answer": result["answer"],
                    "citation_validation": result.get("citation_quality"),
                    "final_status": result["status"],
                    "token_usage": trace.get("token_usage"),
                    "error_details": None,
                }
            except Exception as exc:
                row = {"question_id": case["id"], "final_status": "runner_error",
                       "error_details": str(exc)[:300]}
            row["execution_time_s"] = round(time.perf_counter() - case_started, 3)
            rows.append(row)
            if len(rows) % 10 == 0:
                print(f"Prompt {version}: {len(rows)}/{len(cases)}", flush=True)

        counts = Counter(x["final_status"] for x in rows)
        latencies = sorted(x["execution_time_s"] for x in rows)
        recall_hits = 0
        recall_total = 0
        for case, row in zip(cases, rows):
            if case["expected_sources"]:
                recall_total += 1
                retrieved_names = {Path(str(s)).name for s in row.get("retrieved_sources", [])}
                recall_hits += bool(expected[case["id"]] & retrieved_names)
        token_rows = [x.get("token_usage") or {} for x in rows]
        output["variants"][version] = {
            "prompt": PROMPT_VARIANTS[version],
            "status_counts": dict(counts),
            "recall_at_5": round(recall_hits / recall_total, 4) if recall_total else "not_measured",
            "avg_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else "not_measured",
            "p95_latency_s": latencies[int(0.95 * (len(latencies) - 1))] if latencies else "not_measured",
            "total_tokens": sum(x.get("total_tokens", 0) for x in token_rows),
            "provider_errors": sum(x["final_status"] in {"runner_error", "generation_unavailable", "retrieval_unavailable"} for x in rows),
            "total_wall_time_s": round(time.perf_counter() - started, 3),
            "results": rows,
        }
        output["status"] = "running"
        out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    output["status"] = "completed"
    output["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    os.environ.pop("RAG_PROMPT_VERSION", None)
    print(json.dumps({k: {"status_counts": v["status_counts"], "recall_at_5": v["recall_at_5"],
                         "avg_latency_s": v["avg_latency_s"], "p95_latency_s": v["p95_latency_s"]}
                      for k, v in output["variants"].items()}, indent=2))


if __name__ == "__main__":
    main()
