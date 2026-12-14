from typing import Protocol


class Embedder(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class VectorSearch(Protocol):
    async def search(self, query: str, allowed: set[str], limit: int) -> list[str]: ...
