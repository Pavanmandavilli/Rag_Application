"""Run evaluations outside the web service, one question at a time."""

from collections import defaultdict
from pathlib import Path
from statistics import fmean
from time import perf_counter

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.agents.agents import RetrieverAgent, build_context, is_refusal
from app.agents.orchestrator import Orchestrator
from app.evals.metrics import retrieval_metrics
from app.schemas.models import Citation, RetrievedChunk


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=2000)
    reference: str | None = Field(default=None, min_length=1)
    relevant_pages: list[Citation] = Field(default_factory=list)
    expect_refusal: bool = False

    @model_validator(mode="after")
    def validate_labels(self):
        if self.expect_refusal:
            if self.relevant_pages:
                raise ValueError("Refusal cases must have no relevant pages")
        elif not self.reference or not self.relevant_pages:
            raise ValueError("Provide a reference answer and at least one relevant page")
        if any(not page.document.strip() for page in self.relevant_pages):
            raise ValueError("A source filename cannot be empty")
        return self


def load_cases(path: Path) -> list[EvalCase]:
    cases = []
    with path.open(encoding="utf-8-sig") as dataset:
        for number, line in enumerate(dataset, 1):
            if not line.strip():
                continue
            try:
                cases.append(EvalCase.model_validate_json(line))
            except ValidationError as exc:
                raise ValueError(f"{path} line {number} — {exc}") from exc
    if not cases:
        raise ValueError(f"{path} has no evaluation cases")
    return cases


class RecordingRetriever(RetrieverAgent):
    """Keep the exact ranked chunks from the graph, without a second search."""

    async def retrieve(self, question: str) -> list[RetrievedChunk]:
        self.chunks = await super().retrieve(question)
        return self.chunks


async def final_response(graph: Orchestrator, question: str):
    answer, citations, done = None, [], False
    async for event, data in graph.run(question):
        if event == "error":
            raise RuntimeError(data["message"])
        if event == "answer":
            answer = data["content"]
        elif event == "citations":
            citations = data["citations"]
        elif event == "done":
            done = True
    if not done or not answer or not answer.strip():
        raise RuntimeError("Incomplete graph response")
    return answer, citations


async def evaluate(cases, retriever: RecordingRetriever, graph=None, judge=None):
    if (graph is None) != (judge is None):
        raise ValueError("Full evaluation requires both the graph and RAGAS judge")
    if graph is not None and graph.retriever is not retriever:
        raise ValueError("The graph must use the evaluation retriever")
    settings = retriever.settings
    k = settings.top_k
    if k < 1:
        raise ValueError("TOP_K must be positive")
    results = []
    values = defaultdict(list)
    for case in cases:
        scores, errors = {}, {}
        row = {**case.model_dump(), "scores": scores, "errors": errors}
        results.append(row)
        if graph is None and case.expect_refusal:
            row["skipped"] = "Refusal requires the full pipeline"
            continue

        retriever.chunks = []
        start = perf_counter()
        try:
            if graph is None:
                await retriever.retrieve(case.question)
            else:
                answer, citations = await final_response(graph, case.question)
                row.update(answer=answer, citations=citations)
        except Exception as exc:
            errors["pipeline"] = type(exc).__name__
        row["latency_ms"] = round((perf_counter() - start) * 1000, 2)
        chunks = retriever.chunks
        row["retrieved"] = [
            chunk.model_dump(mode="json", exclude={"content"}) for chunk in chunks
        ]
        if errors:
            continue

        scores.update(retrieval_metrics(chunks, case.relevant_pages, k))
        if graph is not None:
            refused = is_refusal(answer)
            scores["refusal_accuracy"] = float(refused == case.expect_refusal)
            if not case.expect_refusal:
                scores["answer_rate"] = float(not refused)
                expected = {(p.document, p.page) for p in case.relevant_pages}
                cited = {(c["document"], c["page"]) for c in citations}
                scores["citation_precision"] = len(cited & expected) / max(1, len(cited))
                scores["citation_recall"] = len(cited & expected) / len(expected)
                if not refused:
                    context = build_context(chunks, settings.max_context_chars)
                    judged, failures = await judge.score(
                        case.question, answer, case.reference, context
                    )
                    scores.update(judged)
                    errors.update(failures)

        for name, score in scores.items():
            values[name.replace("reciprocal_rank@", "mrr@")].append(score)

    return {
        "mode": "full" if graph else "retrieval_only",
        "top_k": k,
        "min_score": settings.min_score,
        "embedding_model": settings.embedding_model,
        "llm_provider": settings.llm_provider if graph else None,
        "llm_model": getattr(settings, f"{settings.llm_provider.lower()}_model", None)
        if graph else None,
        "cases": len(results),
        "failed": sum(bool(row["errors"]) for row in results),
        "skipped": sum("skipped" in row for row in results),
        "summary": {
            name: {"mean": fmean(samples), "count": len(samples)}
            for name, samples in values.items()
        },
        "results": results,
    }
