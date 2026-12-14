from contextlib import asynccontextmanager
from dataclasses import dataclass

from infrastructure.clients.polza import PolzaClient
from infrastructure.config.settings import DATA, LOCAL, Settings
from infrastructure.db.qdrant.chunk_repository import QdrantChunkRepository
from infrastructure.rag.retriever import Retriever


@dataclass
class AppContainer:
    retriever: Retriever
    polza: PolzaClient | None
    vectors: QdrantChunkRepository | None


@asynccontextmanager
async def create_app(*, online=False, hybrid=False):
    retriever = Retriever(DATA)
    client = PolzaClient(Settings.load()) if online or hybrid else None
    vectors = None
    try:
        if hybrid:
            vectors = QdrantChunkRepository(
                LOCAL / "qdrant", client, client.settings.embedding_model, retriever.chunks
            )
            retriever.vectors = vectors
        yield AppContainer(retriever, client, vectors)
    finally:
        if vectors:
            vectors.close()
        if client:
            await client.close()
