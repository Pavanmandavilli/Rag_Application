"""Binary relevance by (original filename, one-based PDF page)."""

from collections.abc import Sequence
from math import log2

from app.schemas.models import Citation, RetrievedChunk


def retrieval_metrics(
    chunks: Sequence[RetrievedChunk], relevant_pages: Sequence[Citation], k: int
) -> dict[str, float]:
    """Score the first k chunk positions, crediting each relevant page only once."""
    if k < 1:
        raise ValueError("k must be positive")
    relevant = {(page.document, page.page) for page in relevant_pages}
    if not relevant:
        return {}

    hits = []
    seen = set()
    for rank, chunk in enumerate(chunks[:k], 1):
        key = (chunk.document, chunk.page)
        if key in relevant and key not in seen:
            hits.append(rank)
            seen.add(key)

    dcg = sum(1 / log2(rank + 1) for rank in hits)
    ideal = sum(1 / log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return {
        f"precision@{k}": len(hits) / k,
        f"recall@{k}": len(hits) / len(relevant),
        f"reciprocal_rank@{k}": 1 / hits[0] if hits else 0.0,
        f"ndcg@{k}": dcg / ideal,
        f"hit_rate@{k}": float(bool(hits)),
    }
