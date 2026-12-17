"""Descarga artículos de Wikipedia (API pública de MediaWiki) con la fecha de su revisión."""
import os
import time
from dataclasses import dataclass

import requests

API = "https://en.wikipedia.org/w/api.php"
# Wikimedia pide identificarse: pon tu contacto en WIKI_CONTACT si vas a descargar mucho
HEADERS = {"User-Agent": f"wiki-rag/0.1 ({os.getenv('WIKI_CONTACT', 'portfolio project')}) python-requests"}

# Secciones sin contenido útil
SKIP_SECTIONS = {"see also", "references", "notes", "further reading", "external links",
                 "bibliography", "sources", "citations", "in culture", "in popular culture"}


@dataclass
class Page:
    title: str
    url: str
    text: str
    date: str   # AAAA-MM-DD de la última revisión
    revid: int


def _get(params: dict) -> dict:
    """GET con reintentos: Wikipedia responde 429 si se pide muy rápido."""
    for attempt in range(5):
        r = requests.get(API, params={**params, "format": "json", "formatversion": 2}, headers=HEADERS, timeout=30)
        if r.status_code == 429:
            time.sleep(min(float(r.headers.get("Retry-After", 2 ** attempt)), 30))
            continue
        r.raise_for_status()
        time.sleep(0.3)
        return r.json()
    r.raise_for_status()
    return {}


def fetch_page(title: str) -> Page:
    data = _get({"action": "query", "prop": "extracts|revisions", "explaintext": 1, "redirects": 1,
                 "rvprop": "ids|timestamp", "titles": title})
    page = data["query"]["pages"][0]
    if page.get("missing") or not page.get("extract"):
        raise ValueError(f"Wikipedia no tiene el artículo «{title}»")
    rev = page["revisions"][0]
    return Page(title=page["title"], url="https://en.wikipedia.org/wiki/" + page["title"].replace(" ", "_"),
                text=page["extract"], date=rev["timestamp"][:10], revid=rev["revid"])
