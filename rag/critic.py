"""Revisor de sentido: el LLM compara cada frase del guion con la fuente.

Complementa la verificación numérica de verify.py, que no detecta comparaciones falsas
("71 kg, as heavy as a car") ni cifras reales aplicadas a otra cosa.
"""
import re
from typing import Literal

from pydantic import BaseModel

from rag.llm import chat_json

SYSTEM = """You are a strict fact-checker for an educational YouTube channel for teens.
You compare each sentence of a script against a SOURCE TEXT and judge it. You are picky:
a wrong fact shown to kids is worse than a boring sentence."""

PROMPT = """SOURCE TEXT:
\"\"\"
{source}
\"\"\"

Judge each numbered sentence below:
{sentences}

Be STRICT on facts and LENIENT on wording. The only question is: would a teen come away
believing something FALSE? These are FINE and must be "supported" or "no_claim":
- paraphrases and kid-friendly simplifications ("scientists" for "LIGO Collaboration",
  "super smart" for "among the most intelligent", "nothing, not even light, escapes")
- emotional or style words ("crazy", "insane", "mind-blowing", "Crazy, right?")
- OBVIOUS figurative hype that nobody takes literally: "so fast they break physics",
  "it will make your head explode", "this animal is a living superhero", "faster than you can blink"
  (when the real number is in the script). This hype is WANTED: it gives the video energy.
- dropping "usually"/"about" when the number is still essentially right

Verdicts:
- "supported": the factual claim matches the SOURCE TEXT (paraphrase is fine).
- "no_claim": no factual claim (style, emotion, transitions like "But it gets crazier.").
- "misleading": uses a real number/fact from the source but applies it to the wrong thing,
  exaggerates it (e.g. "up to" turned into "always"), or mixes up species/objects.
- "unsupported": a concrete factual claim that is not in the SOURCE TEXT (e.g. "through holes
  the size of a coin" when no size is given), a fact that sounds literal but is false
  ("octopuses have no eyes"), OR a measurable comparison that is wrong
  ("71 kg, as heavy as a small car" -> a car weighs over 1000 kg).
  Figurative hype is never "unsupported".

Return one check per sentence, same order, with the sentence id. For anything not
"supported"/"no_claim", the reason must say what is wrong in under 20 words."""


class ClaimCheck(BaseModel):
    id: int
    verdict: Literal["supported", "no_claim", "misleading", "unsupported"]
    reason: str


class Review(BaseModel):
    checks: list[ClaimCheck]


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 3]


def review_sentences(sentences: list[tuple[str, str]], source: str,
                     block: tuple[str, ...] = ("misleading", "unsupported")) -> list[str]:
    """sentences: lista de (etiqueta, frase). Devuelve problemas legibles.
    `block`: veredictos que cuentan como problema (en la apertura solo 'misleading').
    Se revisa en grupos pequeños (los JSON largos a veces salen cortados) y, si el revisor
    falla, no se aborta: se devuelve un aviso para revisión manual."""
    problems = []
    for start in range(0, len(sentences), CHUNK):
        chunk = sentences[start:start + CHUNK]
        numbered = "\n".join(f"{i}. {s}" for i, (_, s) in enumerate(chunk, 1))
        try:
            review = chat_json(SYSTEM, PROMPT.format(source=source, sentences=numbered), Review, temperature=0.0)
        except RuntimeError as e:
            problems.append(f"meaning reviewer failed for {len(chunk)} sentences ({type(e).__name__}): review manually")
            continue
        for c in review.checks:
            if c.verdict in block and 1 <= c.id <= len(chunk):
                label, sentence = chunk[c.id - 1]
                problems.append(f'{label}: "{sentence}" is {c.verdict.upper()}: {c.reason}')
    return problems


CHUNK = 12
