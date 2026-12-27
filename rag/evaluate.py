"""Mide recuperación (hit rate, MRR) y fidelidad de las respuestas. Guarda el detalle en data/rag/eval.json."""
import json
import time

from rag import config
from rag.answer import answer
from rag.eval_set import QUESTIONS
from rag.models import Hit
from rag.search import MODES, Retriever

DEPTH = 10  # hasta qué posición se busca el trozo correcto para el MRR


def _plain(s: str) -> str:
    return " ".join(s.lower().split())


def rank_of(hits: list[Hit], title: str, passage: str) -> int | None:
    """Posición (desde 1) del primer trozo del artículo correcto que contiene el pasaje."""
    for i, h in enumerate(hits, 1):
        if h.chunk.title == title and _plain(passage) in _plain(h.chunk.text):
            return i
    return None


def retrieval_metrics(ranks: list[int | None]) -> dict:
    """hit@k: en qué fracción de preguntas el trozo correcto está entre los k primeros.
    MRR: promedio de 1/posición (1 = siempre primero; no encontrado cuenta 0)."""
    n = len(ranks) or 1
    out = {f"hit@{k}": sum(1 for r in ranks if r and r <= k) / n for k in (1, 3, 5)}
    out["mrr"] = sum(1 / r for r in ranks if r) / n
    return out


def evaluate_search(retriever: Retriever) -> dict:
    answerable = [q for q in QUESTIONS if q[1]]
    for _, title, passage in answerable:  # un pasaje que no está en el índice falsearía las métricas
        if not any(c.title == title and _plain(passage) in _plain(c.text) for c in retriever.chunks.values()):
            print(f"  AVISO: el pasaje «{passage}» no está en el índice ({title})")
    results = {}
    for mode in MODES:
        if mode == "reranker" and not retriever.reranker:
            continue
        ranks, times = [], []
        for question, title, passage in answerable:
            t0 = time.time()
            hits = retriever.search(question, mode, DEPTH)
            times.append(time.time() - t0)
            ranks.append(rank_of(hits, title, passage))
        results[mode] = {**retrieval_metrics(ranks), "ms": 1000 * sum(times) / len(times), "ranks": ranks}
    return results


def evaluate_answers(retriever: Retriever) -> tuple[dict, list[dict]]:
    rows = []
    for i, (question, title, passage) in enumerate(QUESTIONS, 1):
        t0 = time.time()
        hits = retriever.search(question, "reranker" if retriever.reranker else "hibrida")
        a = answer(question, hits)
        cited = [hits[c.source - 1] for c in a.claims]
        rows.append({
            "pregunta": question, "con_respuesta": bool(title), "respondio": a.answered,
            "cita_esperada": bool(title) and rank_of(cited, title, passage) is not None,
            "borrador": a.drafted, "pasaron_primero": a.passed_first, "finales": len(a.claims),
            "similitud": max((h.similarity or 0 for h in hits), default=0),
            "segundos": time.time() - t0, "respuesta": a.render(), "descartado": a.rejected, "motivo": a.reason, "fallo_modelo": a.failed,
            # lo que necesita el juez (rag/judge.py): cada frase con el trozo que cita
            "afirmaciones": [{"frase": c.sentence, "cita": c.quote, "titulo": h.chunk.title,
                              "seccion": h.chunk.section, "texto": h.chunk.text} for c, h in zip(a.claims, cited)],
        })
        print(f"  {i}/{len(QUESTIONS)} [{rows[-1]['segundos']:.0f}s] {'respondió' if a.answered else 'sin información'}"
              f": {question}", flush=True)
    yes = [r for r in rows if r["con_respuesta"]]
    no = [r for r in rows if not r["con_respuesta"]]
    drafted = sum(r["borrador"] for r in rows)
    metrics = {
        "respondidas (de las que tienen respuesta)": sum(r["respondio"] for r in yes) / len(yes),
        "citan el pasaje esperado": sum(r["cita_esperada"] for r in yes) / len(yes),
        "abstención correcta (sin respuesta)": sum(not r["respondio"] and not r["fallo_modelo"] for r in no) / len(no),
        "preguntas en que el modelo falló": sum(r["fallo_modelo"] for r in rows) / len(rows),
        "afirmaciones que pasan sin reparar": sum(r["pasaron_primero"] for r in rows) / drafted if drafted else 0.0,
        "segundos por pregunta": sum(r["segundos"] for r in rows) / len(rows),
    }
    return metrics, rows


def run(retriever: Retriever, search_only: bool = False) -> dict:
    n = sum(1 for q in QUESTIONS if q[1])
    print(f"Índice: {len(retriever.chunks)} trozos · {n} preguntas con respuesta, {len(QUESTIONS) - n} sin ella")
    search = evaluate_search(retriever)
    print(f"\nRecuperación ({config.EMBED_MODEL})\n{'método':<12}{'hit@1':>8}{'hit@3':>8}{'hit@5':>8}{'MRR':>8}{'ms':>8}")
    for mode, m in search.items():
        print(f"{mode:<12}{m['hit@1']:>8.0%}{m['hit@3']:>8.0%}{m['hit@5']:>8.0%}{m['mrr']:>8.3f}{m['ms']:>8.0f}")
    report = {"fecha": time.strftime("%Y-%m-%d %H:%M"), "recuperacion": search,
              "modelos": {"embeddings": config.EMBED_MODEL, "llm": config.LLM_MODEL}}
    if not search_only:
        print(f"\nRespuestas ({config.LLM_MODEL})")
        report["respuestas"], report["detalle"] = evaluate_answers(retriever)
        print()
        for name, value in report["respuestas"].items():
            print(f"{name:<45}{value:>7.1f}" if "segundos" in name else f"{name:<45}{value:>7.0%}")
        print("\nOJO: la fidelidad la decide el mismo verificador que filtra las respuestas; no es un juez "
              "independiente.")
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = config.DATA_DIR / ("eval_busqueda.json" if search_only else "eval.json")
    path.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Detalle guardado en {path}")
    return report
