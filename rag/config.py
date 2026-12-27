"""Parámetros del RAG. Todo lo que se puede querer cambiar está aquí."""
import os
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"   # fuera de Git
INDEX_DIR = DATA_DIR / "chroma"
COLLECTION = "wiki"

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
LLM_NUM_CTX = int(os.getenv("RAG_NUM_CTX", "8192"))

EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "nomic-embed-text:v1.5")
EMBED_GPU_LAYERS = int(os.getenv("RAG_EMBED_GPU_LAYERS", "0"))  # 0 = en CPU: la GPU se comparte
LLM_MODEL = os.getenv("RAG_LLM_MODEL", "qwen2.5:14b")

# reordena los candidatos de la híbrida; "" lo desactiva y no hace falta torch
RERANK_MODEL = os.getenv("RAG_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

CHUNK_CHARS = 1200      # ~300 tokens: un tema por trozo
OVERLAP_CHARS = 200     # se repiten las últimas frases del trozo anterior
MIN_CHUNK_CHARS = 80

CANDIDATES = 20         # cuántos trozos aporta cada buscador antes de fusionar
TOP_K = 5               # cuántos trozos se le pasan al modelo
RRF_K = 60              # constante habitual de Reciprocal Rank Fusion
MIN_SIMILARITY = float(os.getenv("RAG_MIN_SIMILARITY", "0.60"))  # filtro grueso: solo lo claramente ajeno
