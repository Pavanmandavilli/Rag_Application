import argparse
import asyncio
import json
from pathlib import Path


async def run(cases, retrieval_only):
    from app.agents.orchestrator import Orchestrator
    from app.api.deps import get_embedding_provider, get_llm_provider, get_orchestrator, get_retriever
    from app.core.config import get_settings
    from app.evals.runner import RecordingRetriever, evaluate
    from app.vector_db.db import dispose_engine

    settings = get_settings()
    try:
        retriever = RecordingRetriever(get_retriever(), settings)
        if retrieval_only:
            return await evaluate(cases, retriever)

        from app.evals.judge import RagasJudge

        pipeline = get_orchestrator()
        graph = Orchestrator(
            router=pipeline.router,
            retriever=retriever,
            answerer=pipeline.answerer,
            checker=pipeline.checker,
            bus=pipeline.bus,
            settings=settings,
        )
        judge = RagasJudge(get_llm_provider(), get_embedding_provider(), settings.request_timeout)
        return await evaluate(cases, retriever, graph, judge)
    finally:
        await dispose_engine()


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the indexed document Q&A system.")
    parser.add_argument("--dataset", type=Path, default=Path(__file__).with_name("dataset.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("logs/evals.json"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--retrieval-only", action="store_true", help="Skip generation and judging")
    modes.add_argument("--check", action="store_true", help="Validate dataset only")
    args = parser.parse_args()

    from app.evals.runner import load_cases

    try:
        cases = load_cases(args.dataset)
        if args.check:
            print(f"Validated {len(cases)} cases from {args.dataset}")
            return 0
        if args.dataset.resolve() == args.output.resolve():
            parser.error("Report path must differ from dataset path")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report = asyncio.run(run(cases, args.retrieval_only))
        args.output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))

    for name, stat in report["summary"].items():
        print(f"{name:24} {stat['mean']:.4f}  (n={stat['count']})")
    print(f"{report['cases']} cases, {report['failed']} failed, {report['skipped']} skipped")
    print(f"Report saved to {args.output}")
    return int(bool(report["failed"]) or not report["summary"])


if __name__ == "__main__":
    raise SystemExit(main())
