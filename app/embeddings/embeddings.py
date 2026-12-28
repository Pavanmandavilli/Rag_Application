from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer


class EmbeddingProvider(Embeddings):

    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)
        self.dimension: int = self.model.get_sentence_embedding_dimension()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await self.aembed_documents(texts)

    async def embed_one(self, text: str) -> list[float]:
        return await self.aembed_query(text)
