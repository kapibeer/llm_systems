from typing import Protocol


class Embedder(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class VectorSearch(Protocol):
    async def search(self, query: str, allowed: set[str], limit: int) -> list[str]: ...


class BatchVectorSearch(Protocol):
    async def search_many(
        self, queries: list[str], allowed: list[set[str]], limit: int
    ) -> list[list[str]]: ...
