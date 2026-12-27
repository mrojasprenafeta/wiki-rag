"""uso (desde la raíz del proyecto, con Ollama abierto):

    python -m rag ingest                      # carga los artículos de rag/topics.txt
    python -m rag ingest "Narwhal" "Comet"    # o los que se indiquen
    python -m rag search "how deep is it"     # solo búsqueda, con puntajes
    python -m rag ask "How many hearts does an octopus have?"
    python -m rag eval [--solo-busqueda]
    python -m rag judge                       # un juez independiente (Gemini) califica la última evaluación
"""
import argparse
import sys

from rag import config
from rag.answer import answer
from rag.embeddings import OllamaEmbedder
from rag.ingest import ingest, read_topics
from rag.search import MODES, Retriever
from rag.store import ChromaStore


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="python -m rag", description="RAG sobre Wikipedia")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", help="cargar artículos").add_argument("titles", nargs="*")
    s = sub.add_parser("search", help="buscar trozos")
    s.add_argument("question")
    s.add_argument("--modo", choices=MODES, default="hibrida")
    a = sub.add_parser("ask", help="preguntar")
    a.add_argument("question")
    a.add_argument("--detalle", action="store_true", help="mostrar trozos usados y lo descartado")
    sub.add_parser("eval", help="medir la calidad").add_argument("--solo-busqueda", action="store_true")
    sub.add_parser("judge", help="calificar la última evaluación con Gemini")
    args = parser.parse_args(argv)
    if args.command == "judge":  # no necesita el índice ni Ollama
        from rag.judge import run as judge
        return judge()

    store, embedder = ChromaStore(), OllamaEmbedder()

    if args.command == "ingest":
        stats = ingest(args.titles or read_topics(), store, embedder)
        print(f"Listo: {stats['nuevos']} cargados ({stats['trozos']} trozos), {stats['sin_cambios']} sin cambios, "
              f"{stats['errores']} con error. Total en el índice: {len(store.all())} trozos.")
        return 1 if stats["errores"] else 0

    reranker = None
    if config.RERANK_MODEL and (args.command in ("ask", "eval") or getattr(args, "modo", "") == "reranker"):
        from rag.rerank import CrossEncoderReranker
        reranker = CrossEncoderReranker()
    elif getattr(args, "modo", "") == "reranker":
        print("El reranker está desactivado (RAG_RERANK_MODEL vacío).")
        return 1
    retriever = Retriever(store, embedder, reranker)
    if not retriever.chunks:
        print("El índice está vacío. Corre primero: python -m rag ingest")
        return 1
    if args.command == "search":
        for i, h in enumerate(retriever.search(args.question, args.modo), 1):
            sim = "" if h.similarity is None else f"  coseno {h.similarity:.3f}"
            print(f"[{i}] {h.score:.4f}{sim}  {h.chunk.title} > {h.chunk.section}\n    {h.chunk.text[:220]}...\n")
        return 0
    if args.command == "ask":
        result = answer(args.question, retriever.search(args.question))
        print(result.render())
        if not result.answered:
            print(f"({result.reason})")
        if args.detalle:
            print("\nTrozos recuperados:")
            for i, h in enumerate(result.hits, 1):
                print(f"  [{i}] {h.chunk.title} > {h.chunk.section}")
            for p in result.rejected:
                print(f"  descartado: {p}")
        return 0

    from rag.evaluate import run
    run(retriever, search_only=args.solo_busqueda)
    return 0


if __name__ == "__main__":
    sys.exit(main())
