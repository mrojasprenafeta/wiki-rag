"""Tipos de datos y las interfaces que permiten cambiar de proveedor (nube) sin tocar el resto."""
from dataclasses import dataclass
from typing import Protocol


@dataclass
class Chunk:
    id: str
    text: str
    title: str
    url: str
    section: str
    date: str          # fecha de la revisión de Wikipedia
    revid: int = 0
    signature: str = ""  # con qué parámetros se indexó (para saber si hay que rehacerlo)


@dataclass
class Hit:
    chunk: Chunk
    score: float                    # puntaje del método usado (coseno, BM25 o RRF)
    similarity: float | None = None  # coseno con la pregunta, si la búsqueda semántica lo encontró


class Embedder(Protocol):
    model: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class VectorStore(Protocol):
    def signature_of(self, url: str) -> str | None: ...

    def replace(self, url: str, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """Borra los trozos anteriores de ese artículo y guarda los nuevos."""

    def query(self, vector: list[float], k: int) -> list[tuple[Chunk, float]]:
        """Los k más parecidos con su similitud coseno."""

    def all(self) -> list[Chunk]: ...
