"""Run the evaluation suite from the command line and write reports/eval_report.{json,md}.

    python scripts/run_eval.py [--k 4] [--fail-under-hit-rate 0.8]
Exit code is non-zero if a quality gate fails, so this can be used in CI.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag_platform.config import get_settings  # noqa: E402
from rag_platform.embeddings import get_embedder  # noqa: E402
from rag_platform.evaluation import evaluate, load_eval_set, to_markdown  # noqa: E402
from rag_platform.llm import build_llm  # noqa: E402
from rag_platform.rag import RAGPipeline  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--eval-set", default="data/eval_set.json")
    ap.add_argument("--judge", action="store_true", help="use the configured LLM as faithfulness judge")
    ap.add_argument("--fail-under-hit-rate", type=float, default=0.0)
    ap.add_argument("--fail-under-abstention", type=float, default=0.0)
    args = ap.parse_args()

    s = get_settings()
    pipeline = RAGPipeline(s, get_embedder(s.embedding_provider, s.embedding_model), build_llm(s.llm_provider, s.llm_model))
    pipeline.ingest_directory(s.docs_dir)
    report = evaluate(pipeline, load_eval_set(args.eval_set), k=args.k, use_llm_judge=args.judge)

    out = Path("reports")
    out.mkdir(exist_ok=True)
    (out / "eval_report.json").write_text(json.dumps(report, indent=2))
    (out / "eval_report.md").write_text(to_markdown(report))
    print(to_markdown(report))

    summary = report["summary"]
    failed = []
    if summary["hit_rate@k"] < args.fail_under_hit_rate:
        failed.append(f"hit_rate@k {summary['hit_rate@k']} < {args.fail_under_hit_rate}")
    if summary["abstention_accuracy"] < args.fail_under_abstention:
        failed.append(f"abstention_accuracy {summary['abstention_accuracy']} < {args.fail_under_abstention}")
    for msg in failed:
        print("QUALITY GATE FAILED:", msg, file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
