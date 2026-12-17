"""Divide un artículo en trozos por sección, con solape. Funciones puras: sin red ni modelos."""
import hashlib
import re

from rag import config
from rag.critic import split_sentences
from rag.models import Chunk
from rag.sources import SKIP_SECTIONS


def sections(text: str) -> list[tuple[str, list[str]]]:
    """[(ruta de sección, párrafos)] a partir del texto plano de Wikipedia ("== Anatomy ==")."""
    out: list[tuple[str, list[str]]] = [("Introduction", [])]
    path: list[str] = []
    skip_level = 0  # nivel de la sección descartada en curso (0 = ninguna)
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        heading = re.fullmatch(r"(=+)\s*(.+?)\s*=+", line)
        if heading:
            level, name = len(heading.group(1)), heading.group(2)
            if skip_level and level > skip_level:
                continue  # subsección de una sección descartada
            skip_level = level if name.lower() in SKIP_SECTIONS else 0
            path = path[: max(level - 2, 0)] + [name]
            if not skip_level:
                out.append((" > ".join(path), []))
        elif not skip_level:
            out[-1][1].append(line)
    return [(name, pars) for name, pars in out if pars]


def _units(paragraphs: list[str], max_chars: int) -> list[str]:
    """Párrafos; los que no caben en un trozo se parten en frases."""
    units: list[str] = []
    for p in paragraphs:
        units += [p] if len(p) <= max_chars else (split_sentences(p) or [p])
    return units


def _tail(text: str, max_chars: int) -> str:
    """Las últimas frases completas que caben en max_chars: es el solape."""
    tail: list[str] = []
    size = 0
    for s in reversed(split_sentences(text)):
        if size + len(s) > max_chars:
            break
        tail.insert(0, s)
        size += len(s) + 1
    return " ".join(tail)


def split_section(paragraphs: list[str], max_chars: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    current = ""
    for unit in _units(paragraphs, max_chars):
        if current and len(current) + len(unit) + 1 > max_chars:
            chunks.append(current)
            current = _tail(current, overlap)
        current = f"{current} {unit}".strip()
    if current:
        chunks.append(current)
    return chunks


def chunk_article(title: str, url: str, text: str, date: str, revid: int = 0, signature: str = "",
                  max_chars: int = config.CHUNK_CHARS, overlap: int = config.OVERLAP_CHARS) -> list[Chunk]:
    """El id depende de artículo + sección + posición: volver a cargar lo mismo no duplica."""
    out = []
    for section, pars in sections(text):
        for i, piece in enumerate(split_section(pars, max_chars, overlap)):
            if len(piece) < config.MIN_CHUNK_CHARS:
                continue
            key = hashlib.sha1(f"{url}|{section}|{i}|{len(out)}".encode()).hexdigest()[:16]
            out.append(Chunk(id=key, text=piece, title=title, url=url, section=section, date=date,
                             revid=revid, signature=signature))
    return out
