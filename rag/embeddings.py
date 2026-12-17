"""Embeddings con Ollama. Otro proveedor = otra clase con los mismos dos métodos."""
import requests

from rag import config

BATCH = 32


class OllamaEmbedder:
    def __init__(self, model: str = config.EMBED_MODEL):
        self.model = model

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH):
            r = requests.post(f"{config.OLLAMA_URL}/api/embed", timeout=300, json={
                "model": self.model, "input": texts[start:start + BATCH],
                "options": {"num_gpu": config.EMBED_GPU_LAYERS},
            })
            r.raise_for_status()
            vectors += r.json()["embeddings"]
        return vectors

    # nomic-embed-text se entrenó con estos prefijos: distinguen un documento de una pregunta
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([f"search_document: {t}" for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([f"search_query: {text}"])[0]
