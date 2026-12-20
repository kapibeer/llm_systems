from hashlib import sha256
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from domain.entities.search import Chunk
from domain.repositories.chunk_repository import Embedder


class QdrantChunkRepository:
    """Версия индекса зависит от модели, идентификаторов и текста фрагментов."""

    def __init__(self, path: Path, embedder: Embedder, model: str, chunks: dict[str, Chunk]):
        self.client = QdrantClient(path=str(path))
        self.embedder = embedder
        self.chunks = chunks
        digest = sha256(model.encode())
        for chunk in chunks.values():
            digest.update(f"\0{chunk.id}\0{chunk.search_text}".encode())
        self.collection = "dune_" + digest.hexdigest()[:16]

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
        if not self.ready():
            raise ValueError("Сначала выполни python -m app.main index")
        [vector] = await self.embedder.embed([query])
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
