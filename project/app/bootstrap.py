from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from qdrant_client import QdrantClient

from domain.catalog import GAMES
from infrastructure.clients.models import ModelClient
from infrastructure.config.settings import DATA, LOCAL, Settings
from infrastructure.db.qdrant.chunk_repository import QdrantChunkRepository
from infrastructure.rag.retriever import Retriever
from usecases.agent import Agent


@dataclass
class AppContainer:
    client: ModelClient | None
    games: dict[str, Retriever]
    indexes: dict[str, QdrantChunkRepository]
    symbol_indexes: dict[str, QdrantChunkRepository] = field(default_factory=dict)

    def agent(self):
        if not self.client:
            raise ValueError("Для агента нужен клиент OpenAI")
        return Agent(self.client, games=self.games)


@asynccontextmanager
async def create_app(*, online=False, hybrid=False):
    games = {k: Retriever(DATA / k) for k in GAMES}
    client = (
        ModelClient(Settings.load(chat=online, embeddings=hybrid)) if online or hybrid else None
    )
    db = None
    indexes = {}
    symbol_indexes = {}
    try:
        if hybrid:
            try:
                db = QdrantClient(path=str(LOCAL / "qdrant"))
            except RuntimeError as exc:
                if "already accessed" not in str(exc):
                    raise
                raise ValueError(
                    "Локальный Qdrant занят. Остановите второй процесс или используйте --lexical для поиска по словам."
                ) from None
            for family, retriever in games.items():
                index = QdrantChunkRepository(
                    LOCAL / "qdrant",
                    client,
                    client.settings.embedding_model,
                    retriever.chunks,
                    family=family,
                    client=db,
                )
                indexes[family] = index
                # Неполный индекс не используется. Поиск по словам доступен сразу.
                if index.ready():
                    retriever.vectors = index
                symbols = QdrantChunkRepository(
                    LOCAL / "qdrant",
                    client,
                    client.settings.embedding_model,
                    {s.id: s for s in retriever.symbols},
                    family=f"{family}_symbols",
                    client=db,
                )
                symbol_indexes[family] = symbols
                if symbols.ready():
                    retriever.symbol_vectors = symbols
        yield AppContainer(client, games, indexes, symbol_indexes)
    finally:
        if db:
            db.close()
        if client:
            await client.close()
