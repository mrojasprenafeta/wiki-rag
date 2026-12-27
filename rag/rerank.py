"""Reranker: un cross-encoder lee la pregunta junto con cada trozo y les vuelve a poner puntaje.

Es más preciso que comparar vectores, pero más lento, así que solo reordena los candidatos de la búsqueda híbrida.
"""
from rag import config


class CrossEncoderReranker:
    def __init__(self, model: str = config.RERANK_MODEL):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.model = model
        self._tokenizer = AutoTokenizer.from_pretrained(model)
        self._model = AutoModelForSequenceClassification.from_pretrained(model).eval()  # en CPU: la GPU se comparte

    def scores(self, question: str, texts: list[str]) -> list[float]:
        batch = self._tokenizer([question] * len(texts), texts, padding=True, truncation=True, max_length=512,
                                return_tensors="pt")
        with self._torch.no_grad():
            return self._model(**batch).logits[:, 0].tolist()
