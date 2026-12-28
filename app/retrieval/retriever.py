import asyncio
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from math import log
from uuid import UUID, uuid4

from langchain.retrievers.ensemble import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_postgres import PGEngine, PGVectorStore
from rank_bm25 import BM25Okapi
from sqlalchemy import text

from app.schemas.models import EmbeddedChunk, RetrievedChunk
from app.vector_db.db import SessionLocal, engine


class Retriever(ABC):
    @abstractmethod
    async def add_document(
        self, document_id: UUID, filename: str, chunks: Sequence[EmbeddedChunk]
    ) -> None: ...

    @abstractmethod
    async def search(self, query: str, top_k: int) -> list[RetrievedChunk]: ...

    async def healthy(self) -> bool:
        return True


def _vector_literal(embedding: Sequence[float]) -> str:
    return "[" + ",".join(map(str, embedding)) + "]"


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class _ScoredPGVectorStore(PGVectorStore):

    async def asimilarity_search(self, query, k=None, **kwargs):
        matches = await self.asimilarity_search_with_score(query, k=k, **kwargs)
        for doc, distance in matches:
            doc.metadata.update(chunk_id=doc.id, vector_score=1.0 - distance)
        return [doc for doc, _ in matches]


class _ScoredBM25(BM25Okapi):
    def _calc_idf(self, nd):
        self.idf = {
            term: log((self.corpus_size + 1) / (frequency + 0.5))
            for term, frequency in nd.items()
        }

    def get_top_n(self, query, documents, n=5):
        terms = set(query).intersection(self.idf)
        if not terms:
            return []
        scores = self.get_scores(terms)
        results = []
        for i in (-scores).argsort(kind="stable")[:n]:
            if scores[i] <= 0:
                break
            doc = documents[i]
            # Never write per-query scores into the shared corpus.
            metadata = {**doc.metadata, "bm25_score": float(scores[i])}
            results.append(doc.model_copy(update={"metadata": metadata}))
        return results


class _ScoredEnsemble(EnsembleRetriever):
    def weighted_reciprocal_rank(self, doc_lists):
        ranked = super().weighted_reciprocal_rank(doc_lists)
        metadata = {}
        for weight, docs in zip(self.weights, doc_lists, strict=True):
            for rank, doc in enumerate(docs, 1):
                scores = metadata.setdefault(doc.id, {"score": 0.0})
                for key in ("vector_score", "bm25_score"):
                    if key in doc.metadata:
                        scores[key] = doc.metadata[key]
                scores["score"] += weight * (self.c + 1) / (self.c + rank)
        for doc in ranked:
            doc.metadata.update(metadata[doc.id])
        return ranked


def _build_index(rows):
    docs = {
        str(row["id"]): Document(
            id=str(row["id"]),
            page_content=row["content"],
            metadata={
                "chunk_id": str(row["id"]),
                "document_id": row["document_id"],
                "document": row["filename"],
                "page": row["page_number"],
                "chunk_index": row["chunk_index"],
            },
        )
        for row in rows
    }
    if not docs:
        return {}, None
    bm25 = BM25Retriever(
        docs=list(docs.values()),
        vectorizer=_ScoredBM25([_tokens(doc.page_content) for doc in docs.values()]),
        preprocess_func=_tokens,
    )
    return docs, bm25


class PgVectorRetriever(Retriever):
    def __init__(self, embeddings: Embeddings):
        self._embeddings = embeddings
        self._store = None
        self._lock = asyncio.Lock()
        self._document_count = -1
        self._docs = {}
        self._bm25 = None

    async def add_document(self, document_id, filename, chunks):
        rows = [
            {
                "id": uuid4(),
                "document_id": document_id,
                "page": c.page,
                "index": c.index,
                "content": c.text,
                "embedding": _vector_literal(c.embedding),
            }
            for c in chunks
        ]

        async with SessionLocal() as session, session.begin():
            await session.execute(
                text("INSERT INTO documents (id, filename) VALUES (:id, :filename)"),
                {"id": document_id, "filename": filename},
            )
            if rows:
                await session.execute(
                    text("""
                        INSERT INTO document_chunks
                            (id, document_id, page_number, chunk_index, content, embedding)
                        VALUES
                            (:id, :document_id, :page, :index, :content,
                             CAST(:embedding AS vector))
                    """),
                    rows,
                )

    async def _get_index(self):
        async with self._lock:
            async with SessionLocal() as session:
                count = await session.scalar(text("SELECT count(*) FROM documents"))
                if count == self._document_count:
                    return self._docs, self._bm25
                result = await session.execute(text("""
                    SELECT dc.id, dc.document_id, d.filename, dc.page_number,
                           dc.chunk_index, dc.content
                    FROM document_chunks dc
                    JOIN documents d ON d.id = dc.document_id
                """))
                rows = result.mappings().all()

            if self._store is None:
                self._store = await _ScoredPGVectorStore.create(
                    engine=PGEngine.from_engine(engine),
                    embedding_service=self._embeddings,
                    table_name="document_chunks",
                    id_column="id",
                    metadata_json_column=None,
                )
            self._docs, self._bm25 = await asyncio.to_thread(_build_index, rows)
            self._document_count = count
            return self._docs, self._bm25

    async def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        if top_k <= 0:
            return []
        docs, bm25 = await self._get_index()
        if bm25 is None:
            return []

        candidate_k = 2 * top_k
        vector = self._store.as_retriever(search_kwargs={"k": candidate_k})
        ensemble = _ScoredEnsemble(
            retrievers=[vector, bm25.model_copy(update={"k": candidate_k})],
            weights=[0.5, 0.5],
            id_key="chunk_id",
        )
        ranked = await ensemble.ainvoke(query)
        chunks = []
        for doc in ranked:
            # A concurrent upload can appear in pgvector after the BM25 snapshot.
            if doc.id not in docs:
                continue
            source = docs[doc.id]
            chunks.append(
                RetrievedChunk(
                    document_id=source.metadata["document_id"],
                    document=source.metadata["document"],
                    page=source.metadata["page"],
                    chunk_index=source.metadata["chunk_index"],
                    content=source.page_content,
                    score=doc.metadata["score"],
                    vector_score=doc.metadata.get("vector_score"),
                    bm25_score=doc.metadata.get("bm25_score", 0.0),
                )
            )
            if len(chunks) == top_k:
                break
        return chunks

    async def healthy(self) -> bool:
        try:
            async with SessionLocal() as session:
                await session.execute(text("SELECT 1"))
            return True
        except Exception:
            return False
