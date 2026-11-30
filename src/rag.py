"""Pipeline de consulta: pregunta → búsqueda híbrida → LLM con SOLO esos chunks → JSON con citas.

    retriever.search (top-k)  →  contexto con [chunk_id]  →  LLM (structured output)
        →  validación: JSON + citas reales  →  (retry con feedback si falla)
        →  AssistantResponse {user_question, system_answer, chunks_related}  →  metrics.jsonl

Validación de citas (además del formato, que garantiza structured outputs):
  - toda cita [id] tiene que ser uno de los chunks recuperados (un id inventado no es rastreable);
  - una respuesta que no es rechazo tiene que citar al menos un chunk;
  - un rechazo no lleva citas.
chunks_related = los chunks CITADOS, en el orden en que los devolvió el retriever.
"""

import re
import sys
import time
import unicodedata
from dataclasses import dataclass

from pydantic import ValidationError

from src import metrics
from src.llm import CallStats, LLMProvider, call_with_backoff, get_provider
from src.prompts import load_prompt
from src.retriever import Retrieved, Retriever
from src.schema import LLM_ANSWER_SCHEMA, AssistantResponse, ChunkRef, LLMAnswer

# Elegido con los evals de retrieval (ver README, "Comparación de chunking").
DEFAULT_INDEX = "section"
DEFAULT_MODE = "hybrid"
DEFAULT_K = 5  # mismo top_k que en los evals
DEFAULT_PROMPT = "generation_v1"

TEMPERATURE = 0  # misma pregunta → misma respuesta (reproducible y evaluable)
MAX_OUTPUT_TOKENS = 600
MAX_RETRIES = 2  # hasta 3 llamadas si la respuesta no pasa la validación

RETRY_MESSAGE = """Tu respuesta anterior no cumple las reglas. Problemas:
{errors}

Respondé de nuevo con el objeto JSON corregido."""

CITATION_RE = re.compile(r"\[([^\[\]\s]+?\.md#[^\[\]\s]+?)\]")


class GenerationError(Exception):
    """El LLM no devolvió una respuesta válida después de todos los intentos."""

    def __init__(self, message: str, last_raw: str):
        super().__init__(message)
        self.last_raw = last_raw


@dataclass
class RAGRun:
    response: AssistantResponse
    retrieved: list[Retrieved]  # todo lo que vio el LLM (los evals lo necesitan)
    refused: bool
    record: dict  # la misma línea que se escribió en metrics.jsonl


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text).split())


def is_refusal(answer: str, refusal_message: str) -> bool:
    return _normalize(refusal_message) in _normalize(answer)


def cited_ids(answer: str) -> list[str]:
    """Ids citados en el texto, sin repetir, en orden de aparición."""
    return list(dict.fromkeys(CITATION_RE.findall(answer)))


def format_context(retrieved: list[Retrieved]) -> str:
    return "\n\n---\n\n".join(
        f"[{r.chunk.chunk_id}] (documento: {r.chunk.source} · sección: {r.chunk.section})\n{r.chunk.content}"
        for r in retrieved
    )


def validate_answer(parsed: LLMAnswer, retrieved_ids: set[str], refusal_message: str) -> list[str]:
    errors = []
    inline = set(cited_ids(parsed.answer))
    unknown = (inline | set(parsed.cited_chunk_ids)) - retrieved_ids
    if unknown:
        errors.append(f"- Citaste ids que no están entre los fragmentos: {sorted(unknown)}. "
                      "Usá solo los ids exactos de los fragmentos recibidos.")
    if is_refusal(parsed.answer, refusal_message):
        if inline:
            errors.append("- Si no tenés la información, respondé solo el texto de rechazo, sin citas.")
    elif not inline:
        errors.append("- Cada dato de la respuesta tiene que llevar su cita entre corchetes, "
                      "ej. [hr_policies.md#licencias-y-vacaciones#0].")
    return errors


def answer_question(question: str, retriever: Retriever, *, k: int = DEFAULT_K,
                    mode: str = DEFAULT_MODE, provider: LLMProvider | None = None,
                    prompt_name: str = DEFAULT_PROMPT, source: str = "cli") -> RAGRun:
    t0 = time.perf_counter()
    emb_tokens_before = retriever.embedding_tokens
    prompt = load_prompt(prompt_name)
    provider = provider or get_provider()
    stats = CallStats()
    record: dict = {}
    error: Exception | None = None
    try:
        retrieved = retriever.search(question, k=k, mode=mode)
        messages = [
            {"role": "system", "content": prompt.render_system()},
            {"role": "user", "content": prompt.render_user(context=format_context(retrieved),
                                                           question=question)},
        ]
        ids = {r.chunk.chunk_id for r in retrieved}
        for attempt in range(1, MAX_RETRIES + 2):
            raw = call_with_backoff(provider, messages, stats, temperature=TEMPERATURE,
                                    max_output_tokens=MAX_OUTPUT_TOKENS,
                                    json_schema=LLM_ANSWER_SCHEMA).text
            try:
                parsed = LLMAnswer.model_validate_json(raw)
                errors = validate_answer(parsed, ids, prompt.refusal_message)
            except ValidationError as e:
                errors = [f"- {'.'.join(map(str, x['loc'])) or 'json'}: {x['msg']}" for x in e.errors()]
            if not errors:
                break
            print(f"[retry] intento {attempt}/{MAX_RETRIES + 1} inválido:\n" + "\n".join(errors),
                  file=sys.stderr)
            messages += [{"role": "assistant", "content": raw},
                         {"role": "user", "content": RETRY_MESSAGE.format(errors="\n".join(errors))}]
        else:
            raise GenerationError(f"El LLM no devolvió una respuesta válida en {MAX_RETRIES + 1} intentos.", raw)

        refused = is_refusal(parsed.answer, prompt.refusal_message)
        cited = set(cited_ids(parsed.answer))
        response = AssistantResponse(
            user_question=question,
            system_answer=parsed.answer,
            chunks_related=[
                ChunkRef(chunk_id=r.chunk.chunk_id, source=r.chunk.source, section=r.chunk.section,
                         content=r.chunk.content, score=r.score, vector_score=r.vector_score,
                         bm25_score=r.bm25_score)
                for r in retrieved if r.chunk.chunk_id in cited
            ],
        )
        record = {"refused": refused, "n_retrieved": len(retrieved), "n_cited": len(cited)}
        return RAGRun(response, retrieved, refused, record)
    except Exception as e:
        error = e
        raise
    finally:
        # Se registra SIEMPRE, salga bien o mal: los intentos fallidos también se pagan.
        emb_tokens = retriever.embedding_tokens - emb_tokens_before
        llm_usd = metrics.llm_cost(provider.model, stats.input_tokens, stats.output_tokens)
        emb_usd = metrics.embedding_cost(retriever.model, emb_tokens)
        record.update({
            "source": source, "index": retriever.index, "mode": mode, "k": k, "prompt": prompt_name,
            "llm_model": provider.model, "embedding_model": retriever.model,
            "success": error is None, "error": type(error).__name__ if error else None,
            "llm_calls": stats.calls, "api_retries": stats.api_retries,
            "input_tokens": stats.input_tokens, "cached_input_tokens": stats.cached_input_tokens,
            "output_tokens": stats.output_tokens, "embedding_tokens": emb_tokens,
            "latency_s": round(time.perf_counter() - t0, 3),
            "price_input_per_1m": metrics.PRICES.get(provider.model, {}).get("input"),
            "price_output_per_1m": metrics.PRICES.get(provider.model, {}).get("output"),
            "cost_usd": None if llm_usd is None or emb_usd is None else round(llm_usd + emb_usd, 8),
        })
        metrics.log_request(record)
