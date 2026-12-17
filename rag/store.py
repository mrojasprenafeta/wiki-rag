"""Base vectorial local (ChromaDB). Para la nube se escribe otra clase que cumpla VectorStore."""
from dataclasses import asdict
from pathlib import Path

from rag import config
from rag.models import Chunk


class ChromaStore:
    def __init__(self, path: Path = config.INDEX_DIR, collection: str = config.COLLECTION):
        import chromadb
        from chromadb.config import Settings

        path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
        self._col = self._client.get_or_create_collection(
            collection, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None)

    @staticmethod
    def _chunk(cid: str, text: str, meta: dict) -> Chunk:
        return Chunk(id=cid, text=text, **meta)

    def signature_of(self, url: str) -> str | None:
        got = self._col.get(where={"url": url}, limit=1, include=["metadatas"])
        return got["metadatas"][0]["signature"] if got["ids"] else None

    def replace(self, url: str, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        self._col.delete(where={"url": url})
        if not chunks:
            return
        metas = [{k: v for k, v in asdict(c).items() if k not in ("id", "text")} for c in chunks]
        self._col.upsert(ids=[c.id for c in chunks], documents=[c.text for c in chunks],
                         embeddings=vectors, metadatas=metas)

    def query(self, vector: list[float], k: int) -> list[tuple[Chunk, float]]:
        n = min(k, self._col.count())
        if not n:
            return []
        got = self._col.query(query_embeddings=[vector], n_results=n,
                              include=["documents", "metadatas", "distances"])
        return [(self._chunk(i, d, m), 1.0 - dist) for i, d, m, dist in
                zip(got["ids"][0], got["documents"][0], got["metadatas"][0], got["distances"][0])]

    def all(self) -> list[Chunk]:
        got = self._col.get(include=["documents", "metadatas"])
        return [self._chunk(i, d, m) for i, d, m in zip(got["ids"], got["documents"], got["metadatas"])]
