"""Formas de buscar: por significado (vectores), por palabras (BM25), combinada (RRF) y combinada con reranker."""
import re

from rank_bm25 import BM25Okapi

from rag import config
from rag.ingest import embed_text
from rag.models import Chunk, Embedder, Hit, VectorStore

MODES = ("semantica", "bm25", "hibrida", "reranker")
_STOP = frozenset("a an and are as at be by can do does for from has have how in is it its of on or that the their "
                  "there these this to was were what when where which who why with".split())


def tokenize(text: str) -> list[str]:
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text.lower())  # "55,000" y "55000" son la misma palabra
    return [w for w in re.findall(r"[a-z0-9]+", text) if w not in _STOP]


def rrf(rankings: list[list[str]], k: int = config.RRF_K) -> dict[str, float]:
    """Reciprocal Rank Fusion: cada lista suma 1/(k + posición). Usa posiciones y no puntajes, porque un coseno
    (0-1) y un BM25 (0-30) no están en la misma escala."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for position, cid in enumerate(ranking, 1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + position)
    return scores


class Retriever:
    def __init__(self, store: VectorStore, embedder: Embedder, reranker=None):
        self.store, self.embedder, self.reranker = store, embedder, reranker
        self.chunks: dict[str, Chunk] = {c.id: c for c in store.all()}
        self._ids = list(self.chunks)
        docs = [tokenize(embed_text(c.title, c.section, c.text)) for c in self.chunks.values()]
        self._bm25 = BM25Okapi(docs) if docs else None  # el índice de palabras se arma en memoria

    def semantic(self, query: str, k: int = config.CANDIDATES) -> list[Hit]:
        found = self.store.query(self.embedder.embed_query(query), k)
        return [Hit(chunk=c, score=sim, similarity=sim) for c, sim in found]

    def keyword(self, query: str, k: int = config.CANDIDATES) -> list[Hit]:
        words = tokenize(query)
        if not self._bm25 or not words:
            return []
        scores = self._bm25.get_scores(words)
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], self._ids[i]))
        return [Hit(chunk=self.chunks[self._ids[i]], score=float(scores[i])) for i in order[:k] if scores[i] > 0]

    def hybrid(self, query: str, k: int = config.CANDIDATES) -> list[Hit]:
        sem, kw = self.semantic(query), self.keyword(query)
        fused = rrf([[h.chunk.id for h in sem], [h.chunk.id for h in kw]])
        similarity = {h.chunk.id: h.similarity for h in sem}
        chunks = {h.chunk.id: h.chunk for h in sem + kw}
        order = sorted(fused, key=lambda cid: (-fused[cid], cid))[:k]
        return [Hit(chunk=chunks[cid], score=fused[cid], similarity=similarity.get(cid)) for cid in order]

    def reranked(self, query: str) -> list[Hit]:
        """Los candidatos de la híbrida, reordenados por el reranker."""
        hits = self.hybrid(query)
        if not hits:
            return []
        scores = self.reranker.scores(query, [embed_text(h.chunk.title, h.chunk.section, h.chunk.text) for h in hits])
        order = sorted(range(len(hits)), key=lambda i: (-scores[i], i))
        return [Hit(chunk=hits[i].chunk, score=float(scores[i]), similarity=hits[i].similarity) for i in order]

    def search(self, query: str, mode: str | None = None, k: int = config.TOP_K) -> list[Hit]:
        mode = mode or ("reranker" if self.reranker else "hibrida")
        method = {"semantica": self.semantic, "bm25": self.keyword, "hibrida": self.hybrid,
                  "reranker": self.reranked}[mode]
        return method(query)[:k]
