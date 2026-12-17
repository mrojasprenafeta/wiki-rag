"""Comprobaciones contra la fuente que no dependen de ningún modelo."""
import re

# Números escritos en palabras (se escaparían de la comprobación). "4 million" con dígito delante sí vale.
NUMBER_WORDS = re.compile(
    r"(?<!\d )\b(eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion|trillion)\b",
    re.I,
)


def _norm(s: str) -> str:
    s = s.lower().replace("’", "'").replace("–", "-").replace("—", "-")
    s = re.sub(r"[^a-z0-9.%/' -]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def numbers(s: str) -> set[str]:
    """Cifras escritas con dígitos, sin separadores de miles: '55,000' -> '55000'."""
    return {n.replace(",", "").rstrip(".") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", s)}


def quote_in_source(quote: str, source: str) -> bool:
    q, src = _norm(quote), _norm(source)
    if len(q) < 25:
        return False
    if q in src:
        return True
    # tolerancia: el 85 % de los trigramas de palabras de la cita deben estar en la fuente
    w = q.split()
    grams = [" ".join(w[i:i + 3]) for i in range(len(w) - 2)]
    return bool(grams) and sum(g in src for g in grams) / len(grams) >= 0.85
