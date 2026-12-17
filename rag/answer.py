"""Responde usando solo los trozos recuperados y verifica cada afirmación antes de mostrarla."""
import re
from dataclasses import dataclass, field
from typing import Callable

from pydantic import BaseModel

from rag import config
from rag.critic import review_sentences
from rag.llm import chat_json
from rag.models import Hit
from rag.verify import NUMBER_WORDS, numbers, quote_in_source

NO_INFO = "No hay información suficiente en las fuentes para responder."

SYSTEM = """You answer questions using ONLY the numbered sources you are given. You never use outside knowledge."""

PROMPT = """SOURCES:
{sources}

QUESTION: {question}

Rules:
- If the sources do not contain the answer, set "answerable" to false and return no claims. A source about a
  similar topic is NOT an answer.
- Otherwise answer in at most 4 short claims. Each claim is one sentence in English, with:
  - "source": the number of the source that proves it
  - "quote": the sentence of THAT source that proves it, copied exactly, word by word
- Write numbers in digits, exactly as the source does. Never convert units or do arithmetic."""

FIX = """

Your previous answer was rejected by a fact-checker:
- {problems}
Fix those claims or drop them. If nothing can be proven, set "answerable" to false."""


class Claim(BaseModel):
    sentence: str
    source: int
    quote: str


class Draft(BaseModel):
    answerable: bool
    claims: list[Claim]


@dataclass
class Answer:
    question: str
    claims: list[Claim]             # solo las verificadas
    hits: list[Hit]
    rejected: list[str] = field(default_factory=list)  # por qué se descartó lo que se descartó
    drafted: int = 0                # afirmaciones del primer borrador
    passed_first: int = 0           # cuántas pasaron sin reparar
    reason: str = ""                # por qué no hay respuesta
    failed: bool = False            # el modelo no entregó una salida válida (no es lo mismo que "no sé")

    @property
    def answered(self) -> bool:
        return bool(self.claims)

    def render(self) -> str:
        if not self.claims:
            return NO_INFO
        cited = sorted({c.source for c in self.claims})
        number = {s: i for i, s in enumerate(cited, 1)}
        lines = [" ".join(f"{c.sentence.strip()} [{number[c.source]}]" for c in self.claims), "", "Fuentes:"]
        for s in cited:
            ch = self.hits[s - 1].chunk
            lines.append(f"[{number[s]}] {ch.title}, sección «{ch.section}» (revisión del {ch.date}): {ch.url}")
            lines += [f'      "{c.quote.strip()}"' for c in self.claims if c.source == s]
        return "\n".join(lines)


# restos del formato de salida: el modelo a veces mete JSON o marcas internas dentro de la frase y luego divaga
_MALFORMED = re.compile(r'<\|?/?tool_call|<\|im_|"(?:source|quote|sentence|claims)"\s*:|[{}]')
MAX_SENTENCE_CHARS = 350


def is_malformed(claim: Claim) -> bool:
    if len(claim.sentence.split()) < 2:  # una palabra suelta no es una afirmación
        return True
    return len(claim.sentence) > MAX_SENTENCE_CHARS or bool(_MALFORMED.search(claim.sentence))


def check_claim(claim: Claim, hits: list[Hit], question: str) -> list[str]:
    """Comprobaciones sin LLM: la cita existe en el trozo citado y las cifras salen de la cita."""
    if not 1 <= claim.source <= len(hits):
        return [f"cites source {claim.source}, which does not exist"]
    text = hits[claim.source - 1].chunk.text
    problems = []
    if not quote_in_source(claim.quote, text):
        problems.append(f"the quote is not an exact sentence from source {claim.source}")
    # quote_in_source tolera pequeñas diferencias: las cifras se exigen aparte, una por una
    invented = numbers(claim.quote) - numbers(text)
    if invented:
        problems.append(f"the quote has numbers that are not in the source: {', '.join(sorted(invented))}")
    extra = numbers(claim.sentence) - numbers(claim.quote) - numbers(question)
    if extra:
        problems.append(f"numbers not in its quote: {', '.join(sorted(extra))}")
    word = NUMBER_WORDS.search(claim.sentence)
    if word and word.group(0).lower() not in claim.quote.lower():
        problems.append(f"number written in words ('{word.group(0)}') that is not in its quote")
    return problems


Reviewer = Callable[[list[tuple[str, str]], str], list[str]]


def verify_claims(claims: list[Claim], hits: list[Hit], question: str,
                  reviewer: Reviewer) -> tuple[list[Claim], list[str]]:
    """(afirmaciones que pasan, problemas). Primero las reglas; el revisor de sentido solo ve lo que pasó."""
    good, problems = [], []
    for claim in claims:
        if is_malformed(claim):  # sin repetir su texto: no se muestra ni se le devuelve al modelo
            problems.append("a claim was malformed: write one plain sentence, with no JSON or tags")
            continue
        found = check_claim(claim, hits, question)
        if found:
            problems.append(f'"{claim.sentence}": {"; ".join(found)}')
        else:
            good.append(claim)
    passed = []
    for source in sorted({c.source for c in good}):  # cada frase se revisa contra SU trozo
        group = [c for c in good if c.source == source]
        flags = reviewer([(f"claim {i}", c.sentence) for i, c in enumerate(group, 1)], hits[source - 1].chunk.text)
        if any("reviewer failed" in f for f in flags):  # sin revisión no se publica
            problems += flags
            continue
        bad = {int(m.group(1)) for f in flags if (m := re.match(r"claim (\d+):", f))}
        passed += [c for i, c in enumerate(group, 1) if i not in bad]
        problems += flags
    return [c for c in claims if c in passed], problems


def format_sources(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{i}] {h.chunk.title} - {h.chunk.section}\n{h.chunk.text}" for i, h in enumerate(hits, 1))


def ask_model(llm: Callable, prompt: str, temperatures: tuple[float, ...]) -> Draft | None:
    """A veces el modelo entra en bucle y Ollama corta. Con la misma temperatura se repite, así que se cambia."""
    for temperature in temperatures:
        try:
            return llm(SYSTEM, prompt, Draft, temperature=temperature)
        except RuntimeError as e:
            print(f"  [rag] sin salida válida con temperatura {temperature}: {e}")
    return None


def answer(question: str, hits: list[Hit], llm: Callable = chat_json, reviewer: Reviewer = review_sentences,
           min_similarity: float = config.MIN_SIMILARITY) -> Answer:
    best = max((h.similarity for h in hits if h.similarity is not None), default=0.0)
    if not hits or best < min_similarity:
        return Answer(question, [], hits, reason=f"ningún trozo se parece lo suficiente (máximo {best:.2f})")
    prompt = PROMPT.format(sources=format_sources(hits), question=question)
    draft = ask_model(llm, prompt, (0.1, 0.6))
    if draft is None:
        return Answer(question, [], hits, reason="el modelo no produjo una respuesta válida", failed=True)
    if not draft.answerable or not draft.claims:
        return Answer(question, [], hits, reason="el modelo dice que las fuentes no contienen la respuesta")
    good, problems = verify_claims(draft.claims, hits, question, reviewer)
    result = Answer(question, good, hits, rejected=problems, drafted=len(draft.claims), passed_first=len(good))
    if len(good) < len(draft.claims):  # una sola reparación; lo que siga fallando se descarta
        second = ask_model(llm, prompt + FIX.format(problems="\n- ".join(problems)), (0.3,))
        if second and second.answerable and second.claims:
            fixed, more = verify_claims(second.claims, hits, question, reviewer)
            result.rejected += more
            if len(fixed) > len(good):
                result.claims = fixed
    if not result.claims:
        result.reason = "ninguna afirmación pasó la verificación"
    return result
