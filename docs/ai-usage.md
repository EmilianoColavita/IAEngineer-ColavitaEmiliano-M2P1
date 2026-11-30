# Uso de IA en el desarrollo

Este proyecto se desarrolló con **Claude Code** (Claude, de Anthropic) como asistente de
programación, dentro de VS Code, con la misma metodología que el Módulo 1. Este documento describe
qué hizo la IA, qué decidió el autor y cómo se controló el resultado.

## Cómo se trabajó

El asistente se configuró con un `CLAUDE.md` con reglas orientadas al aprendizaje: explicar el
concepto antes del código, presentar el plan de cada fase y esperar la aprobación del autor antes
de implementarla, verificar en la documentación oficial los datos de APIs (modelos, precios,
parámetros) y no hacer commits: **los commits los hizo el autor**.

Como referencia se usó el repositorio de clase del módulo (track OrbitAir del instructor): sirvió
para alinear técnicas y nombres (chunking por sección vs. tamaño fijo, BM25 a mano, RRF con k=60,
métricas por evidencia), no para copiar código; el corpus y sus encabezados son distintos.

Las fases 0 a 3 (setup, conocimiento del corpus, chunking, ingesta) se hicieron con plan aprobado
y revisión del autor en cada paso. Por la fecha de entrega, el autor pidió completar las fases
restantes (consulta, búsqueda híbrida, golden dataset, evals, README) en una sola sesión, con las
decisiones recomendadas en cada caso; esas decisiones se listan abajo para su revisión.

## Qué hizo la IA

| Área | Aporte de la IA |
|---|---|
| Conceptos | Explicaciones: embeddings y similitud coseno, distancia vs. similitud en Chroma, chunking y overlap, BM25 (tf, idf, normalización por largo), RRF, precision/recall/MRR, groundedness, LLM-as-judge y sesgo de autoevaluación, costos de un RAG. |
| Código | Redacción del código de `ingest/`, `src/`, `evals/` y `scripts/`, reutilizando y adaptando piezas del M1 (cliente LLM con backoff, métricas de costo, carga de prompts YAML, salida UTF-8). |
| Prompts | Redacción de `generation_v1`, `judge_groundedness_v1` y `judge_correctness_v1`. |
| Golden dataset | Borrador de las preguntas con su evidencia textual y la respuesta esperada. |
| Verificación | Consulta de la documentación oficial de OpenAI (modelos de embeddings, precios, estado de los modelos de chat) y pruebas directas contra la API (qué modelos aceptan `temperature`). |
| Pruebas | Scripts de verificación sin API (`scripts/check_*.py`) y corridas reales de evals. |
| Documentación | Redacción del README y de este documento. |

## Qué decidió el autor

- Corpus **sin modificar**: la estructura (secciones, ids) se deriva en código. (El autor propuso
  reformatearlo como el corpus de clase; se discutió y se descartó por reproducibilidad y porque
  el enunciado lo exige sin cambios.)
- Formato de `chunk_id`: documento + slug de sección + número (`hr_policies.md#licencias-y-vacaciones#0`).
- Golden dataset: borrador de la IA, **revisado por el autor** contra el corpus (37 preguntas candidatas).
- Parámetros de `fixed`: 80 tokens con 20 de overlap, y medir la variante 100/50 en los evals.
- Ingesta que borra y reconstruye la colección (en lugar de actualización incremental).
- Completar las fases finales con las decisiones recomendadas (ver lista).

## Decisiones tomadas por la IA en el cierre (para revisión del autor)

- Modelos: generación con `gpt-5.4-mini` (`gpt-5.4-nano`, el del M1, figura *Deprecated* en la
  doc oficial); juez con `gpt-6-luna`, de otra familia, para evitar el sesgo de autoevaluación.
- Fusión híbrida con RRF (k=60, 20 candidatos por buscador), top_k=5 para el contexto y los evals.
- Golden: las candidatas F3 y F5 pasaron a tipo "parcial" (la documentación responde una parte) y
  se agregaron dos preguntas fuera de alcance nuevas (F5 y F6 del dataset final).
- Etiquetado de chunks esperados **derivado de la evidencia** (frases exactas del corpus), para
  usar la misma etiqueta y la misma fórmula en todas las estrategias.
- Extra credit de re-ranking: no se implementó por tiempo.

## Cómo se controló a la IA (errores detectados)

1. **Modelo deprecado.** El modelo de chat del M1 se iba a reutilizar por inercia; la verificación
   en la documentación oficial mostró que estaba deprecado.
2. **Parámetro no soportado.** `gpt-6-luna` rechaza `temperature`; se detectó probando la API antes
   de escribir el juez, y el cliente pasó a aceptar `reasoning_effort` como alternativa.
3. **Nombre de colección inválido.** La primera prueba de Chroma usó un nombre de 1 carácter
   (mínimo 3); el error quedó documentado para la ingesta.
4. **Expectativas de tests mal planteadas.** Dos checks fallaron por expectativas incorrectas de la
   IA (un conteo de consultas y una regla de stemming que el tokenizador no promete); se corrigieron
   los tests, no el código, y la limitación del stemming quedó documentada.
5. **Datos de API no asumidos.** La normalización de los embeddings (no documentada) se verificó
   midiendo la norma; la métrica de distancia y el comportamiento de Chroma sin función de
   embeddings se verificaron en el código instalado.

## Limitaciones del uso de IA

- **Dataset escrito con ayuda de IA.** Las preguntas tienden a estar bien redactadas; las de
  empleados reales serían más ambiguas. Se mitigó con la revisión manual del autor y con tipos de
  pregunta difíciles (sinónimos, cruces, distractores), pero no reemplaza consultas reales.
- **Mismo dataset para decidir y para medir.** No hubo un conjunto separado (holdout); con un
  corpus de 18 secciones las decisiones son de pocos parámetros, pero el riesgo de sobreajuste existe.
- **Juez automático.** El LLM-as-judge puede equivocarse; se revisaron a mano los casos marcados
  como no fundamentados (ver README).
