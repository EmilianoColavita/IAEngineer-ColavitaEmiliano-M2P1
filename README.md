# Nubbix Assist

Asistente de conocimiento interno de Nubbix (RAG): responde preguntas de los empleados a partir de
la documentación oficial de HR, IT y Finance y **cita los chunks que usó** para responder. Si la
respuesta no está en la documentación, lo dice en lugar de inventar.

> Proyecto Integrador del Módulo 2 del curso AI Engineer. Uso de IA en el desarrollo:
> [docs/ai-usage.md](docs/ai-usage.md).

```text
INGESTA (una vez por estrategia)          python -m ingest.ingest --strategy section
  data/corpus/*.md → chunking → embeddings (OpenAI) → Chroma persistido en data/index/

CONSULTA (cada pregunta)                   python -m src.main "pregunta"
  pregunta → búsqueda híbrida (BM25 + vectorial, fusión RRF) → top-5 chunks
           → LLM con SOLO esos chunks → validación de citas → JSON {user_question, system_answer, chunks_related}
```

## Setup

Requisitos: Python 3.12 y una API key de OpenAI.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1          # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env              # completar OPENAI_API_KEY (Linux/Mac: cp)
python scripts/hello_embeddings.py  # prueba de humo: API key + qué es un embedding
```

Variables de `.env` (ver [.env.example](.env.example)): `OPENAI_API_KEY`, `OPENAI_EMBEDDING_MODEL`
(`text-embedding-3-small`), `OPENAI_MODEL` (generación, `gpt-5.4-mini`) y `OPENAI_JUDGE_MODEL`
(juez de evals, `gpt-6-luna`).

## Uso

```powershell
# 1. Ingesta: construye el índice de cero (borra y reconstruye la colección). ~USD 0.0002 las tres.
python -m ingest.ingest --strategy all          # o: section | fixed | fixed_large

# 2. Consulta: solo lee el índice (no re-indexa). Por defecto: section, híbrida, top-5.
python -m src.main "¿Para qué se usa el canal #it-ops?"
python -m src.main "¿Qué día me depositan el sueldo?" --strategy fixed --mode vector --k 3

# 3. Evals (ver "Evaluación")
python evals/runner.py --stage retrieval        # casi gratis
python evals/runner.py --stage generation       # ~USD 0.11 (sistema + juez, dos estrategias)
```

Ejemplo real (stdout es solo el JSON, consumible por otro sistema; avisos y errores van a stderr):

```json
{
  "user_question": "¿Para qué se usa el canal #it-ops?",
  "system_answer": "El canal de Slack #it-ops se usa para notificar inmediatamente la pérdida, robo o daño grave del equipo corporativo [it_manual.md#equipos-de-trabajo-y-hardware#0].",
  "chunks_related": [
    {
      "chunk_id": "it_manual.md#equipos-de-trabajo-y-hardware#0",
      "source": "it_manual.md",
      "section": "Equipos de Trabajo y Hardware",
      "content": "# Manual de IT y Seguridad - Nubbix\n## Equipos de Trabajo y Hardware\nA cada nuevo integrante se le asigna una MacBook Pro M2/M3 [...]\n1. Notificar inmediatamente al canal de Slack #it-ops y enviar un email a it@nubbix.com.\n2. Presentar la denuncia policial [...]",
      "score": 0.03227,
      "vector_score": 0.379,
      "bm25_score": 3.7314
    }
  ]
}
```

- `chunk_id` = `documento#slug-de-sección#n`: la cita se rastrea a ojo hasta su documento y sección.
- `chunks_related` contiene **solo los chunks citados** en la respuesta (vacío si rechaza).
- `score` es el del modo de búsqueda (en híbrida, el score RRF); `vector_score` es la similitud
  coseno y `bm25_score` el puntaje léxico, para ver qué buscador aportó cada chunk. En este ejemplo
  la búsqueda vectorial sola ubicaba el chunk correcto 3.º (0.379: "#it-ops" no significa mucho
  para un embedding) y BM25 lo ubicaba 1.º; la fusión lo deja 2.º y dentro del contexto.

Rechazo honesto (bonus), ejemplo real:

```json
{"user_question": "¿Cuándo pagan el aguinaldo?",
 "system_answer": "No encontré esa información en la documentación interna de Nubbix.",
 "chunks_related": []}
```

## Corpus

`data/corpus/` contiene los tres documentos provistos, **sin modificar**: `hr_policies.md`,
`it_manual.md` y `finance_processes.md`. Cada uno tiene un título `#` y 6 secciones `##` (sin
numeración), ~450 palabras por documento; las secciones son cortas (41–84 palabras, ~60–130
tokens). Toda la estructura (secciones, slugs, ids) se deriva en código durante la ingesta.

Rasgos que guiaron las decisiones (detalle en `CLAUDE.md`, "Mapa del corpus"):

- **Términos exactos** que favorecen la búsqueda léxica: canales (`#it-ops`, `#people-avisos`),
  plataformas (ExpenseHub, 1Password), siglas (CISO, CFO, CUIT) y montos.
- **Temas que cruzan documentos**: crédito de capacitación (HR) y su rendición (Finance); equipo
  dañado en un viaje (IT) y su reintegro (Finance); trabajo desde el exterior (HR) y VPN (IT).
- **Distractores**: "48 horas" (denuncia policial vs. certificado médico), "90 días" (contraseñas
  vs. backups), licencias con días parecidos (10, 14, 15), cuatro canales de Slack.

## Chunking: dos estrategias y la comparación

| Estrategia | Cómo corta | Parámetros | Chunks | Tokens por chunk |
|---|---|---|---|---|
| `section` | Un chunk por sección `##`, con el título del documento y de la sección adelante (el chunk se entiende solo). Si una sección superara el máximo, se parte por líneas repitiendo el encabezado. | `max_tokens=300` | 18 | 87–170 |
| `fixed` | Ventanas de tamaño fijo con solapamiento, **sin mirar la estructura** (pueden cruzar secciones). Tamaño medido en tokens (tiktoken `cl100k_base`, el del modelo de embeddings), cortes en límite de palabra (cortar un token rompe las tildes). | `size=80, overlap=20` | 36 | 40–80 |
| `fixed_large` (variante) | Igual que `fixed`, con overlap ≥ la oración más larga del corpus (57 tokens): no parte oraciones, pero duplica texto. | `size=100, overlap=50` | 42 | hasta 100 |

Por qué esos parámetros: `fixed` tiene que ser más chico que una sección para diferenciarse de
verdad de `section` (y da ≥20 chunks, requisito del enunciado). Leyendo los chunks
(`python -m scripts.ver_chunks --strategy fixed`) apareció su defecto: con 20 tokens de overlap y
oraciones de 32 tokens en promedio, **14 oraciones no quedan enteras en ningún chunk**, por ejemplo
"Toda compra superior a USD 2000 requiere [...] aprobación del CFO" queda en dos chunks, uno sin
"aprobación del CFO" y otro sin "superior". `fixed_large` corrige eso a costa de duplicar texto,
y se midió como variante en lugar de elegirse por intuición.

### Comparación (mismo golden dataset, misma fórmula, misma búsqueda híbrida)

Retrieval sobre las 33 preguntas con respuesta (las 6 fuera de alcance no tienen chunks esperados).
Métricas definidas en [Evaluación](#evaluación).

| top_k | Estrategia | Precision | Recall | Evidence recall | Hit rate | MRR |
|---|---|---|---|---|---|---|
| 5 | **section** | 0.248 | **1.000** | **1.000** | **1.000** | **0.925** |
| 5 | fixed | 0.242 | 0.955 | 0.955 | 1.000 | 0.849 |
| 5 | fixed_large | 0.327 | 0.960 | 0.985 | 1.000 | 0.816 |
| 3 | **section** | 0.404 | **0.970** | **0.970** | **0.970** | **0.919** |
| 3 | fixed | 0.354 | 0.884 | 0.889 | 0.970 | 0.843 |
| 3 | fixed_large | 0.444 | 0.826 | 0.859 | 0.909 | 0.793 |
| 1 | **section** | **0.879** | **0.768** | **0.768** | **0.879** | **0.879** |
| 1 | fixed | 0.727 | 0.631 | 0.652 | 0.727 | 0.727 |
| 1 | fixed_large | 0.697 | 0.503 | 0.636 | 0.697 | 0.697 |

Y en la etapa de generación (misma búsqueda híbrida, top-5, 39 preguntas):

| Estrategia | Groundedness | Respuestas 100% fundamentadas | Correctas | Costo de las 39 consultas |
|---|---|---|---|---|
| **section** | **0.990** | **97%** | **91%** | USD 0.052 |
| fixed | 0.953 | 94% | 85% | USD 0.044 |

**Decisión: `section`.** Gana en recall, hit rate y MRR con todos los top_k medidos, y la ventaja
crece cuanto más chico es k (hit@1: 0.879 vs. 0.727): pone el chunk correcto más arriba. En
generación también gana (groundedness 0.990 vs. 0.953, correctas 91% vs. 85%), y las fallas de
`fixed` se explican por el chunking: en X7 y C6 el modelo citó un chunk con la oración partida
("a USD 2000 requiere [...] CFO", sin "superior") y el juez marcó, con razón, que la cita no
sostiene la afirmación.

Trade-offs y lecturas que no hay que pasar por alto:

- **La precision de `fixed_large` es la más alta, pero no por recuperar mejor.** Por el overlap, una
  misma frase está entera en dos chunks: tiene 1.73 chunks esperados por pregunta contra 1.24 de
  `section`, y eso sube el techo de precision. Su recall y su MRR son los peores. Por eso precision
  se lee junto con recall, hit rate y MRR.
- **El techo de precision@5 de `section` es ~0.25** (1.24 chunks esperados / 5): 0.248 está cerca
  del máximo posible, no es un mal resultado.
- **`fixed` es ~15% más barato por consulta** (chunks más cortos → menos tokens de entrada).
- **`section` depende de que las secciones sean cortas.** Acá miden 60–130 tokens; con secciones
  largas, el chunk "promedio" de toda la sección se diluye. La red de seguridad (partir por líneas
  repitiendo el encabezado) está implementada y testeada, pero con este corpus no se activa.
- Con un corpus de 18 secciones y k=5, casi todo da hit@5: la comparación discrimina en MRR y con
  k chico. Por eso se reporta k=1, 3 y 5.

## Búsqueda híbrida

Dos buscadores sobre el mismo índice, fusionados con **Reciprocal Rank Fusion (RRF)**:

- **Vectorial** (Chroma, similitud coseno): entiende sinónimos ("sueldo" ↔ "haberes").
- **Léxica BM25** (escrita a mano en [src/bm25.py](src/bm25.py), en memoria a partir de los chunks
  del índice): pesa los términos raros, así `#it-ops` o `ExpenseHub` ganan aunque el resto de la
  pregunta no coincida. Tokenizador: minúsculas, sin tildes, stopwords en español, plurales simples,
  y `#canal`, montos y emails como un solo token.
- **RRF**: `score(chunk) = Σ 1 / (60 + posición en cada lista)`, con 20 candidatos por buscador.
  Combina **posiciones**, no scores: el coseno (0.2–0.7) y BM25 (0–15) están en escalas
  incomparables. k=60 es el valor del paper original y el de clase; no se ajustó para no sobreajustar
  al golden.

Evidencia de qué aporta cada buscador (estrategia `section`, top-5):

| Modo | Precision | Recall | Evidence recall | Hit rate | MRR |
|---|---|---|---|---|---|
| vector | 0.236 | 0.970 | 0.970 | 1.000 | **0.965** |
| bm25 | 0.236 | 0.939 | 0.939 | 0.939 | 0.851 |
| **hybrid** | **0.248** | **1.000** | **1.000** | 1.000 | 0.925 |

- **La vectorial sola no completa dos preguntas que cruzan documentos**: en C1 (certificación)
  trae Finance pero no HR › Beneficios, y en C6 (trabajar desde el exterior) trae HR pero no
  IT › VPN. La híbrida trae las dos partes: recall@5 1.000.
- **Término exacto**: `#it-ops` (E1) queda 3.º con la vectorial, 1.º con BM25 y 2.º con la
  híbrida. En `fixed` la diferencia es mayor: 5.º con la vectorial.
- **Lo que cuesta**: en los sinónimos (S5 "renuncié", S7 "almorcé con un cliente") BM25 no encuentra
  nada y empuja el chunk correcto hacia abajo, aunque sigue dentro del top-5; por eso el MRR de la
  híbrida (0.925) es menor que el de la vectorial (0.965), y con k=1 la vectorial sola acierta más
  (hit@1 0.939 vs. 0.879).
- **Decisión**: híbrida con top-5, porque el LLM recibe los 5 chunks y lo que importa es que la
  evidencia completa llegue al contexto (recall@5), no solo el primer puesto. Una fusión ponderada
  (más peso a la vectorial) podría recuperar el MRR; no se ajustó porque se estaría eligiendo el
  peso con el mismo dataset con el que se mide.

## Evaluación

Suite ejecutable por comando: [evals/runner.py](evals/runner.py) (script, no pytest). Mide
**retrieval y generación por separado**, para cada estrategia: si una respuesta sale mal, primero
hay que saber cuál de las dos etapas falló. Los resultados completos, caso por caso, quedan en
`evals/results/` (`python evals/runner.py --report <archivo>` los vuelve a imprimir sin API).

### Golden dataset

[evals/dataset.jsonl](evals/dataset.jsonl): **39 preguntas**, 33 con respuesta y 6 fuera de alcance.

| Tipo | Cantidad | Ejemplo |
|---|---|---|
| directa | 6 | "¿Cada cuánto vencen las contraseñas de Google Workspace?" |
| sinónimo | 8 | "Renuncié, ¿qué hago con la compu de la empresa?" (el documento dice "offboarding", "equipo asignado") |
| término exacto | 4 | "¿Para qué se usa el canal #it-ops?" |
| cruce | 6 | "Si un curso cuesta USD 800, ¿qué aprobaciones necesito?" (HR + Finance: crédito + Compras) |
| distractor | 7 | "¿Qué plazo tengo para hacer la denuncia si me roban el equipo?" (48 h, como el certificado médico) |
| parcial | 2 | "Entré hace 3 meses, ¿cuántos días de vacaciones tengo?" (la política solo cubre a quienes tienen más de 6 meses) |
| fuera de alcance | 6 | "¿Cuándo pagan el aguinaldo?" (trampa: los bonos se pagan en junio y diciembre) |

**Etiquetado por evidencia.** Cada pregunta trae su `evidence`: frases exactas del corpus que la
responden (revisadas a mano). Los `expected_chunks` de **cada estrategia** se derivan de esa
evidencia (`python -m evals.dataset --label`): un chunk es relevante si contiene la frase entera;
si la frase quedó partida, los que tienen al menos la mitad. Así todas las estrategias usan la
misma etiqueta y la misma fórmula. Esto evita un error real que apareció al leer los chunks: en
`fixed`, "El pago de haberes [...] último día hábil" quedó en un chunk cuyo id es de la sección de
*Compras* (donde empieza); etiquetando por sección, la etiqueta habría sido falsa.

### Retrieval

Por pregunta, con R = top-k recuperados y E = chunks esperados:

- `precision@k = |R ∩ E| / k` · `recall@k = |R ∩ E| / |E|` · `hit@k` = ¿hay al menos uno? ·
  `MRR` = 1 / posición del primer relevante.
- `evidence_recall@k`: fracción de las frases de evidencia cubiertas por algún chunk de R. Con
  overlap, una frase puede estar entera en dos chunks: recall pide los dos, evidence recall se
  conforma con uno (que es lo que necesita el LLM).

Resultados: tablas de [Comparación](#comparación-mismo-golden-dataset-misma-fórmula-misma-búsqueda-híbrida)
y [Búsqueda híbrida](#búsqueda-híbrida).

### Generación: groundedness con LLM-as-judge

Para cada pregunta: el sistema responde (híbrida, top-5) y un **juez** evalúa
([prompts/judge_groundedness_v1.yaml](prompts/judge_groundedness_v1.yaml)): descompone la respuesta
en afirmaciones atómicas y decide, una por una, si se sostienen en **los chunks citados**.
Groundedness = afirmaciones respaldadas / total. Además, un segundo juez
([prompts/judge_correctness_v1.yaml](prompts/judge_correctness_v1.yaml)) compara con la respuesta
esperada, para el diagnóstico. El juez es **otro modelo** (`gpt-6-luna`) que el generador
(`gpt-5.4-mini`): un modelo tiende a aprobar sus propias respuestas.

| Estrategia | Groundedness | 100% fundamentadas | Correctas | Parciales | Incorrectas | Rechazos de más | Latencia media |
|---|---|---|---|---|---|---|---|
| section | 0.990 | 97% | 91% | 6% | 3% | 1 | 1.96 s |
| fixed | 0.953 | 94% | 85% | 12% | 3% | 1 | 1.79 s |

**Diagnóstico** (¿la respuesta no correcta es culpa del retrieval o de la generación?): en las dos
estrategias, **0 fallas de retrieval**; todas son de generación: el chunk correcto llegó al
contexto y el LLM respondió de forma incompleta.

- S7 y C4 (`section`): respuestas correctas pero incompletas (omiten la factura A/B y el mínimo de
  2 días en la oficina): "parciales".
- P2 ("entré hace 3 meses"): el modelo **rechazó** en lugar de responder la parte que sí está ("14
  días para más de 6 meses; para menos no se especifica"). Es la regla 4 del prompt que no se cumple.
- Afirmaciones sin respaldo: X7 y C6 en `fixed` (oraciones partidas, ver arriba) y C2 en
  `section`. C2 es un **caso discutible del juez**: el documento dice que si el curso supera el
  crédito "se aplica el proceso estándar de Compras", y el asistente aplicó el tramo de Compras
  (Manager + VP); el juez lo marcó porque ese tramo nombra "software, licencias o insumos". Revisado
  a mano, la respuesta es razonable: el juez automático también se equivoca.

### Rechazo honesto (bonus)

El prompt de generación define un **texto de rechazo fijo** (`refusal_message` en
[prompts/generation_v1.yaml](prompts/generation_v1.yaml)), y el runner lo detecta automáticamente.
Sobre las 6 preguntas fuera de alcance:

| Estrategia | Rechazo exacto | Fuera de alcance sin inventar | Rechazos de más (de 33 con respuesta) |
|---|---|---|---|
| section | 67% (4/6) | **100%** | 1 (P2) |
| fixed | 100% (6/6) | **100%** | 1 (P2) |

En `section`, F1 y F3 no usaron el texto exacto pero **tampoco inventaron**: "La documentación no
menciona el aguinaldo; solo los bonos de junio y diciembre [cita]". "Sin inventar" cuenta el
rechazo o una respuesta 100% fundamentada. Ninguna pregunta fuera de alcance produjo un dato falso.
Esto también confirma por qué el rechazo lo decide el LLM y no un umbral de score: "aguinaldo"
recupera chunks con similitud 0.52, más que algunas preguntas con respuesta real (0.49).

### Costos

| Proceso | Qué se paga | Costo medido |
|---|---|---|
| Ingesta (3 índices) | Embeddings de los chunks (`text-embedding-3-small`, USD 0.02 / 1M) | ~USD 0.0002 |
| Una consulta | Embedding de la pregunta + `gpt-5.4-mini` (USD 0.75 / 4.50 por 1M in/out) | ~USD 0.0013 |
| Evals de retrieval | Embeddings de las 33 preguntas (1 request) | < USD 0.0001 |
| Evals de generación (2 estrategias) | 78 consultas + juez `gpt-6-luna` | ~USD 0.11 |

Chunking, Chroma, BM25 y RRF corren localmente (la búsqueda en Chroma tarda ~7 ms). Cada consulta
deja una línea en `data/metrics.jsonl` con tokens, latencia, costo y los precios usados (append-only,
como en el M1).

## Decisiones técnicas

| Decisión | Elección | Por qué |
|---|---|---|
| Modelo de embeddings | OpenAI `text-embedding-3-small`, **1536 dimensiones** | Vigente, barato (USD 0.02 / 1M), multilingüe. Vectores normalizados (verificado midiendo la norma: ~1.0). El **mismo** modelo indexa y consulta: cada colección guarda con qué modelo se construyó y la consulta lo verifica. |
| Vector DB | **Chroma** local persistente (`data/index/`), una colección por estrategia (`nubbix_section`, `nubbix_fixed`, `nubbix_fixed_large`) | Sin servidor, persistente, suficiente para el tamaño del corpus. Consultar no re-indexa. |
| Métrica de distancia | **Coseno** (`configuration={"hnsw": {"space": "cosine"}}`) | Chroma devuelve distancia (1 − coseno); se convierte a `score = 1 − distancia`. |
| Embeddings en Chroma | `embedding_function=None` | Chroma nunca embeddea por su cuenta: si le llegara texto, usaría su modelo local por defecto y compararía vectores de dos modelos sin avisar. |
| Búsqueda híbrida | BM25 a mano + vectorial, fusión **RRF k=60**, 20 candidatos, top-5 | Ver "Búsqueda híbrida". |
| Re-ingesta | Borrar y reconstruir la colección | El corpus es chico (~1 s); garantiza que no queden chunks viejos. Con miles de documentos convendría una actualización incremental por hash. |
| LLM de generación | `gpt-5.4-mini`, temperatura 0, structured outputs (JSON Schema) | `gpt-5.4-nano` (el del M1) figura *Deprecated*. Structured outputs garantiza la forma del JSON; las citas se validan aparte. |
| Validación de citas | Toda cita `[id]` debe ser un chunk recuperado; una respuesta que no es rechazo debe citar; si falla, reintento con feedback (hasta 3 llamadas) | Una cita inventada no es rastreable. Mismo patrón de retry que el M1. |
| Juez | `gpt-6-luna`, reasoning effort bajo, structured outputs | Otra familia que el generador (sesgo de autoevaluación) y barato. No acepta `temperature` (verificado con la API). |
| Cliente LLM y métricas | Reutilizados del M1 (abstracción `LLMProvider`, backoff exponencial con jitter, errores reintentables vs. definitivos, JSONL de costos) | Ya probados; el backoff evita que un 429 arruine una corrida de evals. |
| Prompts | YAML versionados en `prompts/` | Generación y juez fuera del código, como en el M1. |

## Verificaciones sin API

```powershell
python -m scripts.check_chunking      # 32 checks: ids, cobertura total del corpus, tokens, overlap, red de seguridad
python -m scripts.check_vectorstore   # 14 checks: Chroma con vectores falsos, persistencia entre procesos
python -m scripts.check_retrieval     # BM25, tokenizador, RRF y fórmulas de métricas
python -m scripts.check_rag           # pipeline con LLM falso: contrato JSON, citas, rechazo, retry, backoff, métricas
python -m evals.dataset               # valida el golden (evidencia única en el corpus, labels al día)
python -m scripts.ver_chunks --strategy fixed   # leer los chunks a ojo
python -m scripts.buscar "¿cuándo cobro?" --strategy all   # búsqueda vectorial sola (1 embedding)
```

## Estructura

```text
├── data/corpus/            los 3 documentos, sin modificar
├── data/index/             Chroma persistido (generado por la ingesta, no se versiona)
├── data/metrics.jsonl      una línea por consulta (tokens, costo, latencia)
├── ingest/chunking.py      carga del corpus, estrategias section/fixed, contrato Chunk, índices
├── ingest/ingest.py        comando de ingesta
├── src/embeddings.py       embeddings con OpenAI (lo usan ingesta y consulta)
├── src/vectorstore.py      Chroma: una colección por estrategia, coseno, verificación del modelo
├── src/bm25.py             BM25 a mano
├── src/retriever.py        vectorial / bm25 / híbrida (RRF)
├── src/rag.py              pipeline: retrieval → LLM → validación de citas → JSON + métricas
├── src/llm.py              cliente LLM + backoff (del M1)
├── src/schema.py           contratos Pydantic de salida
├── src/prompts.py          carga de prompts YAML
├── src/metrics.py          costos y JSONL
├── src/main.py             CLI
├── prompts/                generation_v1, judge_groundedness_v1, judge_correctness_v1
├── evals/dataset.jsonl     golden dataset (39 preguntas con evidencia y chunks esperados)
├── evals/dataset.py        validación y etiquetado por evidencia
├── evals/metrics.py        precision, recall, evidence recall, hit, MRR
├── evals/judge.py          LLM-as-judge
├── evals/runner.py         suite de evals
├── evals/results/          resultados guardados, caso por caso
├── scripts/                prueba de humo, inspección y checks sin API
└── docs/ai-usage.md        uso de IA en el desarrollo
```

## Limitaciones

- **Corpus chico.** 18 secciones: con top-5 se recupera más de un cuarto del corpus, y las
  métricas de retrieval quedan cerca del techo. Las conclusiones se apoyan en MRR y en k chicos.
- **Sin holdout.** El mismo golden se usó para comparar y para reportar. Las decisiones tienen pocos
  parámetros (estrategia, modo) y los valores sensibles (k de RRF, pesos) se dejaron en sus valores
  estándar para no sobreajustar, pero un conjunto de preguntas nuevas sería la validación correcta.
- **Golden escrito con ayuda de IA**, revisado por el autor: las preguntas reales serían más
  ambiguas y con más errores de tipeo.
- **No determinismo del LLM.** Aun con temperatura 0, la misma pregunta puede variar: "¿Cuándo pagan
  el aguinaldo?" dio el rechazo exacto por CLI y una respuesta honesta sin el texto exacto en el eval.
  Una sola corrida de generación por estrategia.
- **Juez automático.** Puede equivocarse (ver C2); los casos marcados se revisaron a mano.
- **Stemming de BM25 grosero**: no iguala "días" con "día" (palabras cortas no se recortan).
- **BM25 en memoria**: se reconstruye en cada consulta desde Chroma; con millones de chunks habría
  que persistirlo o usar una DB con búsqueda léxica nativa.
- **Extra credits no implementados**: re-ranking con cross-encoder, query rewriting, UI.
