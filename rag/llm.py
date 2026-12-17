"""Cliente mínimo de Ollama con salida JSON validada por un schema de Pydantic."""
import json
import time
from typing import TypeVar

import requests
from pydantic import BaseModel, ValidationError

from rag import config

T = TypeVar("T", bound=BaseModel)

MAX_TOKENS = 3500   # con JSON forzado el modelo a veces entra en bucle: este es el tope
TIMEOUT_S = 600     # total por llamada
STALL_S = 150       # sin ningún token durante este tiempo = colgado


def _required(node):
    """Marca todos los campos como obligatorios: si no, el modelo tiende a omitirlos."""
    if isinstance(node, dict):
        if node.get("type") == "object" and "properties" in node:
            node["required"] = list(node["properties"])
        for v in node.values():
            _required(v)
    elif isinstance(node, list):
        for v in node:
            _required(v)
    return node


def _stream(payload: dict) -> str:
    parts, t0 = [], time.time()
    with requests.post(f"{config.OLLAMA_URL}/api/chat", json=payload, stream=True, timeout=(10, STALL_S)) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            if "error" in chunk:
                raise ValueError(chunk["error"])
            parts.append(chunk.get("message", {}).get("content", ""))
            if chunk.get("done"):
                break
            if time.time() - t0 > TIMEOUT_S:
                raise TimeoutError(f"generación de más de {TIMEOUT_S}s")
    return "".join(parts)


def chat_json(system: str, user: str, schema: type[T], temperature: float = 0.8, retries: int = 2) -> T:
    payload = {
        "model": config.LLM_MODEL,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "format": _required(schema.model_json_schema()),
        "stream": True,
        "keep_alive": "5m",
        "options": {"temperature": temperature, "num_ctx": config.LLM_NUM_CTX, "num_predict": MAX_TOKENS,
                    "repeat_penalty": 1.1},
    }
    error: Exception | None = None
    for _ in range(retries + 1):
        try:
            return schema.model_validate_json(_stream(payload))
        except (requests.Timeout, requests.ConnectionError, ValidationError, ValueError, TimeoutError) as e:
            error = e
            print(f"  [llm] reintento por: {type(e).__name__}")
    raise RuntimeError(f"Ollama falló tras {retries + 1} intentos: {error}")
