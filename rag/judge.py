"""Juez independiente: otro modelo (Gemini) califica respuestas ya guardadas por `eval`.

El verificador de answer.py solo mira si cada frase está respaldada por su trozo. El juez separa dos cosas:
fidelidad (¿está respaldada?) y pertinencia (¿contesta la pregunta?). Y como un juez LLM también se equivoca,
se compara con la calificación de una persona (data/revision_humana.csv).

Necesita GEMINI_API_KEY en el entorno. No usa la GPU ni Ollama.
"""
import csv
import hashlib
import json
import os
import time
from typing import Callable, Literal

import requests
from pydantic import BaseModel

from rag import config

MODELS = [m.strip() for m in os.getenv("RAG_JUDGE_MODELS", "gemini-3.6-flash,gemini-3.5-flash").split(",")]
API = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"
BATCH = 8   # varias respuestas por llamada: la cuota gratuita es pequeña

SYSTEM = """You are a strict, independent grader of a question-answering system. Judge only with the passages
given. Never give credit because a sentence is true in general: it must be supported by its passage and it must
answer the question that was asked, about the same subject."""

PROMPT = """Grade each item.
- "faithful": true only if EVERY sentence of the answer is supported by the passage cited for it.
- "relevance": "answers" (answers the question about the subject asked, even if it adds extra detail),
  "partial" (answers only part of it or is too vague), or "no_answer" (different subject, different question,
  or meaningless text).
- "reason": under 20 words.

Return JSON: {{"verdicts": [{{"id": 1, "faithful": true, "relevance": "answers", "reason": "..."}}]}},
one verdict per item.

{items}"""


class Verdict(BaseModel):
    id: int
    faithful: bool
    relevance: Literal["answers", "partial", "no_answer"]
    reason: str


class Verdicts(BaseModel):
    verdicts: list[Verdict]


def gemini_json(system: str, prompt: str) -> tuple[Verdicts, str]:
    """(veredictos, modelo que respondió). La clave va en la cabecera, nunca en la URL."""
    key = os.getenv("GEMINI_API_KEY", "")
    if not key:
        raise RuntimeError("falta GEMINI_API_KEY en el entorno")
    body = {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}}
    error = ""
    for model in MODELS:
        for wait in (0, 10, 30):   # 503 = alta demanda, suele pasar en segundos
            time.sleep(wait)
            r = requests.post(API.format(model), json=body, headers={"x-goog-api-key": key}, timeout=180)
            if r.status_code == 503:
                error = f"{model}: 503"
                continue
            if not r.ok:           # cuota agotada, modelo no disponible...: probar el siguiente
                error = f"{model}: {r.status_code}"
                break
            text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
            return Verdicts.model_validate_json(text), model
    raise RuntimeError(f"Gemini no respondió ({error})")


def key_of(row: dict) -> str:
    """Identifica una respuesta: si cambia el texto, hay que volver a calificarla."""
    text = row["pregunta"] + "|" + " ".join(a["frase"] for a in row["afirmaciones"])
    return hashlib.sha1(text.encode()).hexdigest()[:10]


def format_item(number: int, row: dict) -> str:
    lines = [f"### Item {number}", f"Question: {row['pregunta']}"]
    for a in row["afirmaciones"]:
        lines += [f"Sentence: {a['frase']}", f"Passage ({a['titulo']} - {a['seccion']}): {a['texto']}"]
    return "\n".join(lines)


def judge_rows(rows: list[dict], cache: dict, llm: Callable = gemini_json) -> dict:
    """Completa `cache` {clave: veredicto} con las respuestas que falten. Lo ya calificado no gasta cuota."""
    pending = [r for r in rows if key_of(r) not in cache]
    for start in range(0, len(pending), BATCH):
        batch = pending[start:start + BATCH]
        items = "\n\n".join(format_item(i, r) for i, r in enumerate(batch, 1))
        try:
            result, model = llm(SYSTEM, PROMPT.format(items=items))
        except (RuntimeError, requests.RequestException, KeyError, ValueError) as e:
            print(f"  juez detenido: {e}. Lo calificado queda guardado; repite el comando más tarde.")
            break
        for v in result.verdicts:
            if 1 <= v.id <= len(batch):
                cache[key_of(batch[v.id - 1])] = {**v.model_dump(exclude={"id"}), "modelo": model}
        print(f"  calificadas {min(start + BATCH, len(pending))}/{len(pending)} ({model})")
    return cache


def is_correct(verdict: dict) -> bool:
    return verdict["faithful"] and verdict["relevance"] == "answers"


def agreement(cache: dict, human: dict[str, bool]) -> dict | None:
    """Cuánto coincide el juez con la persona en las respuestas que ambos calificaron."""
    both = [(human[k], is_correct(v)) for k, v in cache.items() if k in human]
    if not both:
        return None
    return {"comparadas": len(both), "acuerdo": sum(h == j for h, j in both) / len(both),
            "malas_para_la_persona": sum(not h for h, _ in both),
            "malas_detectadas_por_el_juez": sum(not h and not j for h, j in both),
            "buenas_rechazadas_por_el_juez": sum(h and not j for h, j in both)}


def read_human(path) -> dict[str, bool]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    answers = {"si": True, "sí": True, "s": True, "no": False, "n": False}
    return {r["id"]: answers[v] for r in rows if (v := r["correcta"].strip().lower()) in answers}


def write_sheet(rows: list[dict], path) -> None:
    """Hoja para calificar a ciegas (sin el veredicto del juez). No pisa una hoja ya empezada."""
    if path.exists():
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as f:   # así Excel la abre bien
        w = csv.writer(f, delimiter=";")
        w.writerow(["id", "pregunta", "respuesta", "citas", "correcta"])
        for r in rows:
            w.writerow([key_of(r), r["pregunta"], " ".join(a["frase"] for a in r["afirmaciones"]),
                        " | ".join(f"{a['titulo']}: {a['cita']}" for a in r["afirmaciones"]), ""])


def run() -> int:
    source = config.DATA_DIR / "eval.json"
    if not source.exists():
        print("Primero corre: python -m rag eval")
        return 1
    rows = [r for r in json.loads(source.read_text(encoding="utf-8")).get("detalle", []) if r.get("afirmaciones")]
    if not rows:
        print("La evaluación guardada no trae las respuestas con sus fuentes. Corre otra vez: python -m rag eval")
        return 1
    store = config.DATA_DIR / "juez.json"
    cache = json.loads(store.read_text(encoding="utf-8")) if store.exists() else {}
    judge_rows(rows, cache)
    store.write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")
    sheet = config.DATA_DIR / "revision_humana.csv"
    write_sheet(rows, sheet)

    judged = [(r, cache[key_of(r)]) for r in rows if key_of(r) in cache]
    if not judged:
        return 1
    print(f"\nJuez: {len(judged)} de {len(rows)} respuestas calificadas")
    print(f"  fieles a su fuente       {sum(v['faithful'] for _, v in judged)}")
    for name, label in (("answers", "contestan la pregunta"), ("partial", "contestan a medias"),
                        ("no_answer", "no contestan")):
        print(f"  {label:<24} {sum(v['relevance'] == name for _, v in judged)}")
    print(f"  correctas (fiel y contesta) {sum(is_correct(v) for _, v in judged)}")
    for r, v in judged:
        if not is_correct(v):
            print(f"  ✗ {r['pregunta']}\n      {v['reason']}")
    result = agreement({key_of(r): v for r, v in judged}, read_human(sheet))
    if result:
        print(f"\nAcuerdo con la revisión humana: {result['acuerdo']:.0%} de {result['comparadas']}; detectó "
              f"{result['malas_detectadas_por_el_juez']} de {result['malas_para_la_persona']} malas y rechazó "
              f"{result['buenas_rechazadas_por_el_juez']} buenas.")
    else:
        print(f"\nPara medir si el juez acierta, escribe si/no en la columna «correcta» de {sheet} y repite.")
    return 0
