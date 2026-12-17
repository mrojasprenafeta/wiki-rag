"""Carga artículos al índice. Repetible: si un artículo no cambió, no se vuelve a calcular."""
from pathlib import Path
from typing import Callable

from rag import config
from rag.chunking import chunk_article
from rag.models import Embedder, VectorStore
from rag.sources import Page, fetch_page

TOPICS_FILE = Path(__file__).with_name("topics.txt")


def read_topics(path: Path = TOPICS_FILE) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [t.strip() for t in lines if t.strip() and not t.startswith("#")]


def embed_text(title: str, section: str, text: str) -> str:
    """Lo que se convierte en vector lleva título y sección: un trozo suelto ("It can reach 14 m") no dice de qué habla."""
    return f"{title} - {section}\n{text}"


def ingest(titles: list[str], store: VectorStore, embedder: Embedder,
           fetch: Callable[[str], Page] = fetch_page) -> dict:
    stats = {"nuevos": 0, "sin_cambios": 0, "errores": 0, "trozos": 0}
    for title in titles:
        try:
            page = fetch(title)
        except Exception as e:  # un artículo que falla no detiene la carga
            print(f"  ✗ {title}: {e}")
            stats["errores"] += 1
            continue
        signature = f"{page.revid}|{config.CHUNK_CHARS}|{config.OVERLAP_CHARS}|{embedder.model}"
        if store.signature_of(page.url) == signature:
            stats["sin_cambios"] += 1
            print(f"  = {page.title}: sin cambios")
            continue
        chunks = chunk_article(page.title, page.url, page.text, page.date, page.revid, signature)
        vectors = embedder.embed_documents([embed_text(c.title, c.section, c.text) for c in chunks])
        store.replace(page.url, chunks, vectors)
        stats["nuevos"] += 1
        stats["trozos"] += len(chunks)
        print(f"  + {page.title}: {len(chunks)} trozos (revisión del {page.date})")
    return stats
