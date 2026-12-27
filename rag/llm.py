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
    """Pide una respuesta al modelo principal y, si no la consigue, al de respaldo."""
    models = list(dict.fromkeys(m for m in (config.LLM_MODEL, config.LLM_FALLBACK_MODEL) if m))
    payload = {
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "format": _required(schema.model_json_schema()),
        "stream": True,
        "keep_alive": "5m",
        "options": {"temperature": temperature, "num_ctx": config.LLM_NUM_CTX, "num_predict": MAX_TOKENS,
                    "repeat_penalty": 1.1},
    }
    error: Exception | None = None
    for model in models:
        payload["model"] = model
        # el respaldo se descarga al terminar: es grande y la GPU se comparte
        payload["keep_alive"] = "5m" if model == config.LLM_MODEL else 0
        for _ in range(retries + 1):
            try:
                return schema.model_validate_json(_stream(payload))
            except (requests.Timeout, requests.ConnectionError, requests.HTTPError, ValidationError, ValueError,
                    TimeoutError) as e:
                # si falta el modelo principal hay que enterarse; si falta el de respaldo, solo no ayuda
                if isinstance(e, requests.HTTPError) and model == config.LLM_MODEL:
                    raise
                error = e
                print(f"  [llm] {model} falló por: {type(e).__name__}")
                if "repeat limit" in str(e):  # en bucle: repetir con el mismo modelo suele dar lo mismo
                    break
    raise RuntimeError(f"Ollama falló con {' y '.join(models)}: {error}")
