# Nubbix Assist — Proyecto Integrador Módulo 2 (curso AI Engineer)

## Quién soy y cómo quiero que me ayudes

Soy Emiliano, desarrollador junior en IA (vengo de desarrollo web/backend). Este es el **segundo
trabajo entregable** del curso de AI Engineer (el primero fue Nubbix Triage, M1P1). El objetivo es
que yo aprenda a construirlo.

Reglas de trabajo (importantes):

- Antes de escribir código, explicame el concepto y los criterios.
- Cuando revises, señalá errores y mejoras explicando el **por qué**.
- Dame pistas antes que soluciones. Preguntas para pensar son bienvenidas.
- Boilerplate trivial (por ejemplo, contenido de `.gitignore`) podés sugerirlo si te lo pido.
- Respondé en español rioplatense.
- Avanzamos **paso a paso, una fase a la vez**. No adelantes fases futuras salvo que te pregunte.
- **Al empezar cada fase**, antes de escribir código: explicame de qué trata la fase y presentame
  el plan de desarrollo (qué archivos, qué decisiones, cómo se prueba). Esperá mi OK para codear.
  Al terminarla, resumí qué se hizo en cada archivo y cómo se verificó.
- Si consultás algo de una API/SDK que pudo haber cambiado (nombres de modelos, precios,
  firmas del SDK), verificalo en la documentación oficial en vez de asumirlo.
- **Los commits y los push los hago yo, siempre.** Al cerrar una fase, sugerime qué incluir y un
  mensaje de commit, pero no ejecutes `git commit` ni `git push`.

El enunciado completo está en `M2P1.md` (raíz del repo, **fuera de git**). Leelo si necesitás el
detalle de un requisito.

Referencia de clase: `..\Modulo_dos_ai_engineer-master\` (track OrbitAir del instructor). Solo se
publica `starter/` (funciones clave vacías). Sirve para alinear técnicas y nombres con lo visto en
clase, **no para copiar**: el corpus es otro.

## Qué hay que construir

**Nubbix Assist**: chatbot de conocimiento interno (RAG) que responde preguntas de empleados a partir
de 3 documentos (`data/corpus/`: `hr_policies.md`, `it_manual.md`, `finance_processes.md`) y **cita
siempre los chunks que usó**. Salida JSON:

```json
{"user_question": "...", "system_answer": "... [finance_processes.md_0]",
 "chunks_related": [{"chunk_id": "finance_processes.md_0", "source": "finance_processes.md",
                     "content": "...", "score": 0.87}]}
```

Dos procesos separados: **ingesta** (corpus → chunks → embeddings → Chroma persistido, un comando por
estrategia) y **consulta** (pregunta → búsqueda híbrida → LLM con solo esos chunks → JSON con citas).

### Requisitos obligatorios

- Ingesta reproducible por comando; estrategia de chunking **por parámetro**; las dos estrategias
  implementadas; ≥20 chunks con al menos una. Metadatos por chunk: documento, sección, estrategia.
- Chroma local persistente, **una colección por estrategia**. Consultar no re-indexa.
- Búsqueda **híbrida** (léxica + vectorial) con método de combinación documentado (ej. RRF).
- Generación con LLM usando **solo** los chunks recuperados, con citas rastreables.
- Prompts de generación y de juez en `prompts/*.yaml`.
- `evals/dataset.jsonl`: ≥25 preguntas con chunks esperados etiquetados **por estrategia**; incluir
  sinónimos, cruces entre documentos, distractores cercanos.
- `evals/runner.py` (script, no pytest): retrieval (precision/recall, + hit rate y MRR) y generación
  (groundedness, LLM-as-judge) **por separado**, para cada estrategia, mismo dataset y mismo top_k.
- README con setup, ejemplo de comando + JSON, corpus, **tabla comparativa de chunking + decisión**,
  resultados de evals, decisiones técnicas (modelo de embeddings, dimensiones, métrica de distancia,
  vector DB, método híbrido), limitaciones.
- `.env.example` + `requirements.txt`. **Nunca credenciales en el código ni en el repo.**

### Bonus / extra credits

- Bonus: rechazo honesto (preguntas fuera de alcance en el dataset + métrica en el runner + ejemplo).
- Extra: re-ranking con cross-encoder (delta + latencia), query rewriting / multi-query, UI mínima.

### Evaluación

Rúbrica Excelente/Satisfactorio/Insuficiente; aprobación 70/100. Categorías: ingesta y
reproducibilidad, estrategia de chunking, calidad del retrieval, groundedness y respuestas, código y
README.

## Decisiones tomadas

- Se reutilizan piezas del M1 (cliente LLM con backoff, métricas de costo), adaptadas.
- Embeddings: OpenAI `text-embedding-3-small` (1536 dims, USD 0.02/1M tokens, máx. 8192 tokens por
  entrada; verificado en developers.openai.com el 2026-11-28). Mismo modelo para indexar y consultar.
- Vector DB: Chroma local persistente en `data/index/` (no se versiona).
- Python 3.12, venv + pip, versiones fijadas en `requirements.txt`.
- **El corpus no se modifica** (lo exige el enunciado y la ingesta tiene que funcionar con los
  documentos tal como llegan). Toda estructura extra (ids, slugs, numeración) se **deriva en código**
  durante la ingesta.
- Metadatos por chunk: `chunk_id`, `source`, `section`, `strategy`, `chunk_index`, `n_tokens`.
- `chunk_id` = **documento + slug de sección + número** (opción B), ej.
  `hr_policies.md#licencias-y-vacaciones#0`. Si un chunk de tamaño fijo cruza secciones, se usa la
  sección donde **empieza**.
- Golden dataset: borrador de la IA, revisado por el autor (37 candidatas revisadas y aceptadas).
  Idea para la fase 6: etiquetar la **evidencia textual** y mapearla a chunks por estrategia.

## Estructura del repo prevista

```text
IAEngineer-ColavitaEmiliano-M2P1/
├── CLAUDE.md
├── README.md
├── .env.example · requirements.txt · .gitignore
├── data/
│   ├── corpus/          # los 3 .md, sin modificar
│   └── index/           # Chroma persistido (generado, no versionado)
├── ingest/              # ingest.py, chunking.py
├── src/                 # consulta: retriever (vectorial, BM25, RRF), generación, CLI
├── prompts/             # generación y juez (YAML)
├── evals/               # dataset.jsonl, runner.py
├── scripts/             # pruebas de humo y checks sin API
└── docs/ai-usage.md
```

## Plan por fases

0. Setup: estructura, git, venv, `.env`, prueba de humo de embeddings.
1. Conocer el corpus y definir los metadatos de cada chunk.
2. Chunking: dos estrategias (tamaño fijo con overlap vs por encabezados); leer los chunks a ojo.
3. Ingesta: embeddings + Chroma, una colección por estrategia, un comando.
4. Flujo mínimo: búsqueda vectorial → LLM → JSON validado con citas.
5. Búsqueda híbrida: BM25 + RRF, con casos donde cada buscador rescata al otro.
6. Golden dataset (≥25, chunks esperados por estrategia). Se arma desde la fase 1.
7. Evals de retrieval → comparación de chunking y decisión.
8. Generación + juez de groundedness (YAML) + rechazo honesto (bonus).
9. Extra opcional (re-ranking, con delta medido).
10. Cierre: README, ai-usage, ingesta desde cero en un clon limpio, push.

## Estado actual

- Fase 0 (Setup): **completada** (2026-11-28). venv Python 3.12, deps fijadas, Chroma 1.5.9 probado
  (persistente; nombres de colección de ≥3 caracteres; `query` devuelve **distancia** = 1 − coseno).
  `scripts/hello_embeddings.py`: vectores de 1536 dims con norma ≈ 1 (**vienen normalizados**: la
  doc no lo dice, se verificó). Coseno A-B (sinónimos) 0.665 vs A-C (otro tema) 0.259: textos sin
  relación igual dan ~0.25, lo que importa es el orden relativo, no el valor absoluto.
- Fase 1 (Conocer el corpus): **completada** (2026-11-28). Mapa del corpus (abajo), contrato de
  metadatos y `chunk_id` decididos, 37 preguntas candidatas revisadas.
- Fase 2 (Chunking): **implementada, falta decidir parámetros de fixed**. `ingest/chunking.py`
  (`Chunk` Pydantic, `load_corpus`, `chunk_by_section`, `chunk_fixed`, `build_chunks(strategy,
  **params)`, diagnósticos `split_lines` y `uncovered_text`). Conteo con tiktoken `cl100k_base`
  (verificado con `encoding_for_model`); cortes en límite de palabra (un token suelto rompe tildes:
  `'aci�n'`). `start_char`/`end_char` agregados al contrato para rastrear la cita y medir cobertura.
  `scripts/ver_chunks.py` (leer a ojo) y `scripts/check_chunking.py` (32 checks OK).
  Resultados: section = 18 chunks (87–170 tokens, 0 líneas partidas); fixed 80/20 = 36 chunks,
  14 líneas partidas (ej. "Toda compra superior a USD 2000 … CFO" no queda entera en ningún chunk).
  Líneas del corpus: 32 tokens promedio, máx. 57 → overlap < 57 parte oraciones. Barrido:
  80/40 → 52 chunks/1 partida; 100/50 → 42/0; 150/40 → 20/0 (ya casi igual a section).
  **Decidido: fixed = 80/20 por defecto; 100/50 se mide como variante en la fase 7.**
- Fase 3 (Ingesta): **completada** (2026-11-28). `src/embeddings.py` (`embed`, `embedding_model`,
  precios), `src/vectorstore.py` (`VectorStore(strategy)`: `rebuild`, `search` → score = 1 −
  distancia, `all_chunks`, `check_model`; colecciones `nubbix_section` / `nubbix_fixed`, coseno,
  `embedding_function=None` → Chroma no puede embeddear por su cuenta; metadatos del índice con
  modelo, dims y params), `ingest/ingest.py` (`--strategy section|fixed|all`, borra y reconstruye),
  `scripts/buscar.py` (solo vectorial), `scripts/check_vectorstore.py` (14 checks OK, incluye otro
  proceso leyendo de disco). Reintentos: los del SDK por ahora (se unifica en fase 4).
  Ingesta real: section 18 chunks/2375 tokens, fixed 36/2797 tokens (el overlap se paga), total
  USD 0.0001. Borrar `data/index/` + re-ingestar → búsqueda idéntica.
  **Hallazgos de las búsquedas vectoriales** (usar en fases 5-8):
  - "#it-ops": la vectorial FALLA en las dos estrategias (trae Soporte/#it-help; el chunk correcto,
    Equipos, sale 3.º en section y fuera del top-3 en fixed) → caso estrella para BM25 (fase 5).
  - "sueldo" en fixed: el 1.º (`...haberes#0`) empieza en "mediante transferencia…" y NO tiene el
    dato; "último día hábil" quedó en `...compras#1` (id de la sección donde empieza) → etiquetar
    el golden por evidencia textual, no por sección.
  - "USD 2500" en fixed: hacen falta 2 chunks (#0 sin CFO, #1 sin "superior") → recall@1 bajo.
  - "aguinaldo" (fuera de alcance) saca 0.52, más que respuestas reales (0.49 en USD 2500) → no
    hay umbral de score que sirva para el rechazo honesto.
- **Fases 4 a 10: completadas en una sola sesión** (2026-11-29/30), a pedido del autor por la fecha de
  entrega, con las decisiones recomendadas (listadas en `docs/ai-usage.md` para su revisión).
  - Modelos (verificados 2026-11-29): `gpt-5.4-nano` figura **Deprecated** → generación con
    `gpt-5.4-mini` (0.75/4.50, acepta temperature=0); juez `gpt-6-luna` (0.10/0.50, NO acepta
    temperature → reasoning effort "low"), otra familia que el generador.
  - Fase 4: `src/llm.py` (del M1: `LLMProvider`, OpenAI, errores, `call_with_backoff`; + json_schema
    y reasoning_effort), `src/metrics.py`, `src/prompts.py`, `src/schema.py` (`AssistantResponse`,
    `ChunkRef`, `LLMAnswer`), `src/rag.py` (`answer_question`: valida citas ⊆ recuperados, retry con
    feedback, rechazo con texto fijo, métricas en finally), `src/main.py`, `prompts/generation_v1.yaml`.
  - Fase 5: `src/bm25.py` (a mano), `src/retriever.py` (vector / bm25 / hybrid con RRF k=60, 20
    candidatos). Índice extra `fixed_large` (100/50) en `INDEXES` de `ingest/chunking.py`.
  - Fase 6: `evals/dataset.jsonl` (39: las 37 revisadas; F3/F5 → tipo "parcial" P1/P2; +2 fuera de
    alcance nuevas F5/F6, **a revisar por el autor**) con `evidence` textual; `evals/dataset.py`
    deriva `expected_chunks` por índice (`--label`).
  - Fase 7: `evals/metrics.py`, `evals/runner.py --stage retrieval`. section gana en todo k
    (hit@1 0.879 vs 0.727; MRR@5 0.925 vs 0.849). Híbrida: recall@5 1.0 vs 0.97 de la vectorial
    (rescata C1 y C6, cruces), pero MRR menor (BM25 baja sinónimos S5/S7). **Default: section, hybrid, k=5.**
  - Fase 8: `evals/judge.py`, `prompts/judge_*_v1.yaml`, `--stage generation`. section:
    groundedness 0.990, correctas 91%; fixed 0.953, 85% (X7/C6: citó chunks con oración partida).
    0 fallas de retrieval. Rechazo exacto section 67% / fixed 100%; sin inventar 100% en ambas.
    P2 rechaza en vez de responder la parte que hay. C2: juez discutible. Costo ~USD 0.11.
  - Fase 9 (extra): no se hizo re-ranking (por tiempo), documentado.
  - Fase 10: README completo, `docs/ai-usage.md`, checks `check_retrieval` y `check_rag`, prueba
    desde copia limpia.

## Mapa del corpus (fase 1, usar en fases futuras)

- 3 documentos × 6 secciones `##` (+ un título `#` cada uno), ~8 KB, ~450 palabras por documento.
  Secciones **muy cortas**: 41–84 palabras (~60–130 tokens). Por sección salen **18 chunks: menos
  de los 20 mínimos** → la estrategia de tamaño fijo debe dar ≥20.
- Encabezados **sin numeración** (el corpus de clase usa `## 3.1`; su regex no sirve acá).
  Estructura interna: párrafos cortos; listas con `-` (Licencias, Beneficios, Reintegros) y una lista
  numerada (pasos ante robo en IT › Equipos). Un corte por tamaño puede partir esas listas.
- **Términos exactos** (BM25): ExpenseHub, #people-avisos, #nubbix-family, #it-ops, #it-help,
  `it@nubbix.com`, CISO, CFO, VP, CUIT, IVA, MFA, VPN, GitHub/AWS/GCP/Jira, Google Authenticator,
  1Password, MacBook Pro M2/M3, Dell XPS, Nubbix S.A., Performance Review. Montos: $45,000 (home
  office), $20,000 (cumpleaños), $25,000 (comidas), USD 500 (capacitación), USD 200/2000 (compras).
- **Cruces**: capacitación (hr › Beneficios ↔ finance › Capacitación ↔ finance › Compras si supera
  USD 500); equipo dañado/robado en viaje (it › Equipos ↔ it › Soporte ↔ finance › Reintegro);
  sueldo/recibo (finance › Haberes ↔ hr › Home Office ↔ finance › Bonos ↔ hr › Enfermedad); trabajo
  desde el exterior (hr › Home Office ↔ it › VPN en Wi-Fi público); Google Drive (it › datos de
  clientes vs finance › comprobantes).
- **Distractores**: "48 horas" (denuncia policial IT vs certificado médico HR); "90 días"
  (contraseñas vs backups, misma sección vecina); "24 horas" (SLA consultas vs baja de accesos);
  "14/15 días" (vacaciones, remoto en el exterior, anticipación, nacimiento); "10" (matrimonio vs
  días de estudio); 4 canales de Slack; 4 esquemas de aprobación (Tech Lead+CISO, Manager+VP, CFO,
  Manager+Gerencia de People).
- **Huecos** (fuera de alcance): aguinaldo (trampa: bonos en junio/diciembre), licencia de la
  persona gestante (solo se cubre al no gestante), vacaciones con menos de 6 meses, horario,
  coberturas específicas de la prepaga.
- Preguntas candidatas: `evals/preguntas_candidatas.md` (37, a revisar por el autor).
