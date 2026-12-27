# wiki-rag: preguntas sobre Wikipedia con citas verificadas

RAG local (solo el juez de evaluación, opcional, usa una API externa): busca en artículos cargados en una base propia, responde solo con lo que
encontró, cita el trozo que respalda cada frase y descarta lo que no logra verificar. Si las fuentes no alcanzan,
lo dice. Nació de la verificación de fuentes de un generador de guiones propio.

## Cómo funciona

```mermaid
flowchart LR
  subgraph Carga
    W[Wikipedia] --> C[Trozos por sección<br/>con solape] --> E[Embeddings<br/>nomic-embed-text] --> DB[(ChromaDB)]
  end
  subgraph Pregunta
    Q[Pregunta] --> S[Semántica]
    Q --> B[BM25]
    DB --> S
    DB --> B
    S --> F[Fusión RRF<br/>20 candidatos]
    B --> F
    F --> K[Reranker<br/>5 trozos] --> L[LLM local<br/>qwen2.5:14b] --> V{Verificación} --> R[Respuesta con citas<br/>o «no hay información»]
    V -. 1 reparación .-> L
  end
```

## Cómo correrlo

Necesitas Python 3.12 y [Ollama](https://ollama.com) abierto. El modelo de respuestas ocupa unos 10 GB.

```bash
python -m venv .venv
.venv\Scripts\activate          # en Linux o macOS: source .venv/bin/activate
pip install -r requirements.txt
ollama pull nomic-embed-text:v1.5
ollama pull qwen2.5:14b

python -m rag ingest
python -m rag ask "How many hearts does an octopus have?" --detalle
python -m rag search "cuttlefish pupil shape" --modo bm25
python -m rag eval
python tests/test_rag.py
```

`ingest` carga los 20 artículos de `rag/topics.txt`. Repetirlo no duplica: un artículo solo se recalcula si
Wikipedia publicó una revisión nueva o cambió la forma de trocear o el modelo de embeddings. Probado en Windows.

## Archivos

| Archivo | Qué hace |
|---|---|
| `sources.py`, `chunking.py`, `ingest.py` | Descargar, trocear y cargar |
| `embeddings.py`, `store.py`, `llm.py` | Modelos y base vectorial, intercambiables (`models.py`) |
| `search.py`, `rerank.py` | Búsqueda semántica, BM25, combinada y reordenada con un cross-encoder |
| `answer.py`, `verify.py`, `critic.py` | Respuesta y verificación |
| `evaluate.py`, `eval_set.py`, `judge.py` | Métricas, preguntas y juez |

## Decisiones

- **Trozos por sección, ~1.200 caracteres, 200 de solape:** cada uno trata un tema y no se corta una idea. No se
  probaron otros tamaños.
- **Título y sección dentro del texto que se vectoriza:** un trozo suelto ("It can reach 14 m") no dice de qué habla.
- **BM25 además de vectores:** acierta con nombres y cifras exactas.
- **RRF para combinar:** usa posiciones, porque un coseno y un puntaje BM25 no están en la misma escala.
- **Embeddings en CPU:** la GPU queda libre para el modelo de respuestas.
- **Verificación en capas:** la cita debe estar en el trozo citado (`quote_in_source`), las
  cifras deben salir de la cita y un revisor LLM compara cada frase con su trozo (`review_sentences`).
  `quote_in_source` tolera un 15 % de diferencia, por eso las cifras se comprueban aparte.
- **Forma de la salida:** el modelo local a veces devuelve JSON roto, se queda en bucle o entrega palabras
  sueltas. Se reintenta con otra temperatura y se descarta lo que no sea una frase.
- **Corte por similitud 0,60:** solo filtra preguntas claramente ajenas. Los puntajes de preguntas sin respuesta
  (0,55 a 0,75) se cruzan con los de preguntas con respuesta (0,66 a 0,87), así que ningún corte las separa; ahí
  decide el modelo. El valor se eligió mirando el mismo conjunto de evaluación.

## Resultados

986 trozos de 20 artículos, `nomic-embed-text:v1.5` en CPU y `qwen2.5:14b` en una RTX 4080 SUPER.

**Recuperación** (26 preguntas con respuesta; las cifras de esta sección son sin reranker). Las corridas 1 a 3 dieron lo mismo, y es lo que muestra la tabla. En la
corrida 4 la híbrida quedó en hit@1 54 % y MRR 0,654, y la semántica en MRR 0,663.

| Método | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| Semántica | 54 % | 73 % | 81 % | 0,662 |
| BM25 | 46 % | 77 % | 81 % | 0,619 |
| Híbrida (RRF) | 50 % | 69 % | 81 % | 0,635 |

La híbrida **no** mejoró a la semántica en este conjunto. La diferencia es de una o dos preguntas, así que no
permite elegir; se dejó la híbrida por diseño, no porque los números lo demuestren.

**Respuestas** (32 preguntas). El modelo no es determinista y las cifras cambian entre corridas, por eso van cuatro.
Entre la primera y la segunda se agregó el filtro de frases de una palabra; antes de la cuarta se adaptó la instrucción
del revisor LLM a este proyecto (venía de un generador de guiones).

| Métrica | Corrida 1 | Corrida 2 | Corrida 3 | Corrida 4 |
|---|---|---|---|---|
| Respondidas, de las que tienen respuesta | 92 % | 85 % | 92 % (24 de 26) | 88 % (23 de 26) |
| Citan el pasaje esperado | 62 % | 50 % | 58 % (15 de 26) | 54 % (14 de 26) |
| Abstención correcta en preguntas sin respuesta | 100 % | 100 % | 100 % (6 de 6) | 100 % (6 de 6) |
| Afirmaciones que pasan sin reparar | 88 % | 74 % | 83 % | 73 % (27 de 37) |
| Tiempo medio por pregunta | 8 s | 8 s | 7 s | 7 s |

En la corrida 4 el modelo no entregó una salida válida en una pregunta. Con una sola corrida tras el cambio, y la
variación que ya había entre corridas, no se puede atribuir la diferencia al revisor.

«Citan el pasaje esperado» es estricta: varias respuestas correctas citan otro trozo que dice lo mismo.

## Reranker (activado por defecto desde v0.3.0)

Un cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`, unos 90 MB, en CPU) vuelve a ordenar los candidatos de la
búsqueda híbrida. Recuperación:

| Método | hit@1 | hit@3 | hit@5 | MRR | Tiempo por búsqueda |
|---|---|---|---|---|---|
| Híbrida | 50 % | 69 % | 81 % | 0,635 | 29 ms |
| Híbrida + reranker | 65 % | 88 % | 96 % | 0,782 | 290 ms |

De las 26 preguntas, 9 quedaron mejor posicionadas, 17 igual y ninguna peor. Con las reservas de siempre: el conjunto
es chico y las preguntas las redactó el asistente de IA leyendo los trozos.

Respuestas (32 preguntas), respondiendo con los 5 trozos del reranker:

| Métrica | Híbrida (corridas 1 a 4) | Con reranker, corrida A | Con reranker, corrida B |
|---|---|---|---|
| Respondidas | 85 a 92 % | 92 % | 92 % |
| Citan el pasaje esperado | 50 a 62 % | 65 % | 65 % |
| Abstención correcta | 100 % | 100 % | 100 % |
| Afirmaciones que pasan sin reparar | 73 a 88 % | 75 % | 78 % |
| Tiempo medio por pregunta | 7 a 8 s | 7 s | 9 s |

El juez Gemini, sobre las 24 respuestas de la corrida B, dio 22 fieles y 21 que contestan (con la híbrida, corrida 3:
24 y 21). Se cita más veces el pasaje esperado, pero **el juez no ve respuestas mejores**. Desde v0.3.0 `ask` y `eval` usan el reranker; con `RAG_RERANK_MODEL` vacío vuelven a la híbrida.
La primera vez descarga el modelo.

```bash
python -m rag eval --solo-busqueda
python -m rag search "cuttlefish pupil shape" --modo reranker
```

## Juez independiente

La verificación comprueba que cada frase esté respaldada por su trozo, no que responda la pregunta. Para medir eso,
otro modelo (Gemini 3.6 Flash) califica las respuestas guardadas en dos ejes: fidelidad y pertinencia.

| Corrida 3 (revisor anterior), 24 respuestas | |
|---|---|
| Fieles a su fuente | 24 |
| Contestan la pregunta | 21 |
| No la contestan | 3 |

Las tres que no contestan son fieles a su cita: por ejemplo, ante la pregunta por el ojo del calamar gigante dio el
dato del calamar *colosal*. Coinciden con las tres que se ven mal al leer las 24 con el asistente de IA que ayudó a
escribir el código. **Aún no se compara con una calificación humana a ciegas**, así que no se sabe cuánto fiarse del
juez fuera de este conjunto.

```bash
export GEMINI_API_KEY=...        # en PowerShell: $env:GEMINI_API_KEY="..."
python -m rag eval               # guarda respuestas y fuentes
python -m rag judge              # califica (3 llamadas para 24 respuestas)
```

`judge` crea `data/revision_humana.csv`. Al llenar la columna `correcta` con si/no y repetir el comando, informa el
acuerdo entre el juez y la persona.

## Límites conocidos

- El conjunto es pequeño (32 preguntas): una sola pregunta mueve el hit rate unos 4 puntos.
- Las preguntas las redactó el asistente de IA que ayudó a escribir el código, después de leer los trozos.
- El juez es otro LLM y todavía no está calibrado contra una persona. Se usa solo al evaluar: no frena
  respuestas.
- El texto plano de Wikipedia pierde tablas, fórmulas y fichas laterales.
- Solo inglés.

## Siguientes pasos

Control de pertinencia de la respuesta, respuestas reproducibles (semilla fija), API con FastAPI y Docker,
despliegue en la nube, CI/CD y monitoreo de calidad, costo y latencia.

Los textos citados son de Wikipedia, bajo licencia CC BY-SA.
