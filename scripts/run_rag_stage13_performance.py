"""Run three separate 78-question timing trials for a chosen prompt.

Start the local model server, then run:
    python scripts/run_rag_stage13_performance.py A

Repeat after restarting the script/server for independent trials if desired.
Each invocation writes a distinct run entry to outputs/rag_stage13_performance.json.
"""
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from src.rag.answering import answer_question  # noqa: E402
from src.rag.evaluation_dataset import DATASET  # noqa: E402
from src.rag.retrieval import Retriever  # noqa: E402


def main():
    prompt = (sys.argv[1] if len(sys.argv) > 1 else "A").upper()
    if prompt not in {"A", "B", "C", "D"}:
        raise SystemExit("Choose prompt A, B, C, or D.")
    if not os.getenv("LLM_BASE_URL") and not os.getenv("OPENROUTER_API_KEY"):
        raise SystemExit("Set LLM_BASE_URL or OPENROUTER_API_KEY before running.")

    os.environ["RAG_PROMPT_VERSION"] = prompt
    cases = DATASET["cases"]
    retriever = Retriever(index_dir="data/rag_index/strategy_800_150")
    times, tokens, errors = [], [], 0
    started = time.perf_counter()
    for i, case in enumerate(cases, 1):
        trace = {}
        one = time.perf_counter()
        result = answer_question(case["question"], retriever, top_k=5,
                                 max_context_chars=10000, trace=trace)
        times.append(time.perf_counter() - one)
        usage = trace.get("token_usage") or {}
        tokens.append(usage.get("total_tokens", 0))
        errors += result["status"] in {"runner_error", "generation_unavailable", "retrieval_unavailable"}
        if i % 10 == 0:
            print(f"Prompt {prompt}: {i}/{len(cases)}", flush=True)

    ordered = sorted(times)
    entry = {
        "run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "prompt": prompt,
        "model": os.getenv("LLM_MODEL", "default"),
        "questions": len(cases),
        "avg_latency_s": round(sum(times) / len(times), 3),
        "p95_latency_s": round(ordered[int(0.95 * (len(ordered) - 1))], 3),
        "total_latency_s": round(time.perf_counter() - started, 3),
        "total_tokens": sum(tokens),
        "provider_errors": errors,
        "per_question_latency_s": [round(x, 3) for x in times],
    }
    path = ROOT / "outputs/rag_stage13_performance.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"runs": []}
    data.setdefault("runs", []).append(entry)
    data["status"] = "measured" if len(data["runs"]) >= 3 else "in_progress"
    data["required_independent_runs"] = 3
    data["note"] = "Each command invocation is recorded separately; do not combine unlike prompts or models."
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(entry, indent=2))


if __name__ == "__main__":
    main()
