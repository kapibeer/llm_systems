from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from domain.entities.search import Chunk, Symbol
from domain.repositories.chunk_repository import Embedder


class QdrantChunkRepository:
    """Версия индекса зависит от модели, идентификаторов и текста фрагментов."""

    def __init__(
        self,
        path: Path,
        embedder: Embedder,
        model: str,
        chunks: Mapping[str, Chunk | Symbol],
        *,
        family: str,
        client=None,
    ):
        self.client = client if client is not None else QdrantClient(path=str(path))
        self.embedder = embedder
        self.chunks = chunks
        self.family = family
        digest = sha256(model.encode())
        for chunk in chunks.values():
            digest.update(f"\0{chunk.id}\0{chunk.search_text}".encode())
        self.collection = family + "_" + digest.hexdigest()[:16]

    def close(self):
        self.client.close()

    def ready(self):
        return self.client.collection_exists(self.collection) and (
            self.client.count(self.collection).count == len(self.chunks)
        )

    async def build(self, batch_size: int = 16) -> int:
        # Каждый успешный пакет остаётся на диске при обрыве связи.
        known = set()
        if self.client.collection_exists(self.collection):
            points, _ = self.client.scroll(
                self.collection, limit=len(self.chunks), with_payload=True
            )
            known = {p.payload["chunk_id"] for p in points}
        new = [c for c in self.chunks.values() if c.id not in known]
        for offset in range(0, len(new), batch_size):
            batch = new[offset : offset + batch_size]
            vectors = await self.embedder.embed([c.search_text for c in batch])
            if not self.client.collection_exists(self.collection):
                self.client.create_collection(
                    self.collection,
                    vectors_config=models.VectorParams(
                        size=len(vectors[0]),
                        distance=models.Distance.COSINE,
                    ),
                )
            self.client.upsert(
                self.collection,
                points=[
                    models.PointStruct(
                        id=str(uuid5(NAMESPACE_URL, c.id)), vector=v, payload={"chunk_id": c.id}
                    )
                    for c, v in zip(batch, vectors, strict=True)
                ],
            )
        return len(new)

    async def search(self, query: str, allowed: set[str], limit: int) -> list[str]:
        [result] = await self.search_many([query], [allowed], limit)
        return result

    async def search_many(
        self, queries: list[str], allowed: list[set[str]], limit: int
    ) -> list[list[str]]:
        if len(queries) != len(allowed):
            raise ValueError("Для каждого запроса нужен свой набор допустимых ID")
        if not any(allowed):
            return [[] for _ in queries]
        if not self.ready():
            raise ValueError("Сначала выполни python -m app.main index --game all")
        vectors = await self.embedder.embed(queries)
        return [
            self._nearest(vector, ids, limit) if ids else []
            for vector, ids in zip(vectors, allowed, strict=True)
        ]

    def _nearest(self, vector: list[float], allowed: set[str], limit: int) -> list[str]:
        hits = self.client.query_points(
            self.collection,
            query=vector,
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="chunk_id", match=models.MatchAny(any=sorted(allowed))
                    )
                ]
            ),
            limit=limit,
            with_payload=True,
        )
        return [hit.payload["chunk_id"] for hit in hits.points]
