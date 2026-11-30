"""Verificaciones del pipeline de consulta con un LLM y un retriever FALSOS (sin API ni costo).

Uso, desde la raíz del repo:
    python -m scripts.check_rag

Cubre: contrato JSON de salida, citas válidas, rechazo honesto, retry con feedback ante citas
inventadas, backoff ante rate limit, y que cada consulta deje una línea en metrics.jsonl.
"""

import json
import sys
import tempfile
from pathlib import Path

from ingest.chunking import build_chunks
from src import llm, metrics
from src.llm import LLMProvider, LLMResult, RetryableError
from src.prompts import load_prompt
from src.rag import GenerationError, answer_question
from src.retriever import Retrieved
from src.schema import AssistantResponse

REFUSAL = load_prompt("generation_v1").refusal_message
_fallas = 0


def check(cond: bool, msg: str) -> None:
    global _fallas
    print(f"{'OK  ' if cond else 'FAIL'}  {msg}")
    _fallas += not cond


class FakeProvider(LLMProvider):
    """Devuelve las respuestas guionadas en orden. Una excepción en la lista se lanza."""

    name, model = "fake", "gpt-5.4-mini"

    def __init__(self, script):
        self.script = list(script)
        self.calls: list[list[dict]] = []

    def generate(self, messages, **kwargs):
        self.calls.append([dict(m) for m in messages])
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return LLMResult(text=json.dumps(item, ensure_ascii=False), input_tokens=100, output_tokens=20)


class FakeRetriever:
    index, model, embedding_tokens = "section", "text-embedding-3-small", 0

    def __init__(self):
        self.chunks = build_chunks("section")[:3]

    def search(self, question, k=5, mode="hybrid", vector=None):
        self.embedding_tokens += 10
        return [Retrieved(c, 0.03 - i * 0.001, 0.5, 2.0) for i, c in enumerate(self.chunks[:k])]


def main() -> int:
    llm._sleep = lambda s: None  # el backoff no espera de verdad
    tmp = Path(tempfile.mkdtemp()) / "metrics.jsonl"
    metrics.METRICS_PATH = tmp
    r = FakeRetriever()
    a, b = r.chunks[0].chunk_id, r.chunks[1].chunk_id

    print("--- respuesta válida ---")
    p = FakeProvider([{"answer": f"Dato uno [{a}]. Dato dos [{b}].", "cited_chunk_ids": [a, b]}])
    run = answer_question("¿pregunta?", r, provider=p)
    out = AssistantResponse.model_validate_json(run.response.model_dump_json())
    check(set(json.loads(out.model_dump_json())) == {"user_question", "system_answer", "chunks_related"},
          "JSON con el contrato {user_question, system_answer, chunks_related}")
    check([c.chunk_id for c in out.chunks_related] == [a, b], "chunks_related = los citados, en orden del retriever")
    check(all(c.source and c.content for c in out.chunks_related), "cada cita trae documento de origen y contenido")
    check(not run.refused and len(p.calls) == 1, "una sola llamada, no es rechazo")
    sys_msg, user_msg = p.calls[0][0]["content"], p.calls[0][1]["content"]
    check(REFUSAL in sys_msg and "{refusal_message}" not in sys_msg, "el system lleva el texto de rechazo")
    check(f"[{a}]" in user_msg and "¿pregunta?" in user_msg, "el contexto lleva los chunks con su id")

    print("\n--- rechazo honesto ---")
    run = answer_question("¿aguinaldo?", r, provider=FakeProvider([{"answer": REFUSAL, "cited_chunk_ids": []}]))
    check(run.refused and run.response.chunks_related == [], "rechazo: refused=True y sin chunks citados")

    print("\n--- retry con feedback ---")
    p = FakeProvider([{"answer": "Dato [hr_policies.md#inventado#9].", "cited_chunk_ids": []},
                      {"answer": f"Dato [{a}].", "cited_chunk_ids": [a]}])
    run = answer_question("¿pregunta?", r, provider=p)
    check(len(p.calls) == 2, "una cita inventada provoca un reintento")
    feedback = p.calls[1][-1]["content"]
    check("inventado" in feedback and p.calls[1][-2]["role"] == "assistant",
          "el reintento incluye la respuesta anterior y qué estuvo mal")
    check([c.chunk_id for c in run.response.chunks_related] == [a], "la respuesta corregida se acepta")

    p = FakeProvider([{"answer": "Sin citas.", "cited_chunk_ids": []}] * 3)
    try:
        answer_question("¿pregunta?", r, provider=p)
        check(False, "respuesta sin citas 3 veces → GenerationError")
    except GenerationError:
        check(len(p.calls) == 3, "respuesta sin citas 3 veces → GenerationError tras 3 intentos")

    print("\n--- backoff ---")
    p = FakeProvider([RetryableError("429"), {"answer": f"Dato [{a}].", "cited_chunk_ids": [a]}])
    run = answer_question("¿pregunta?", r, provider=p)
    check(run.record["api_retries"] == 1 and run.record["success"], "un 429 se reintenta y la consulta sale bien")

    print("\n--- métricas ---")
    lines = [json.loads(x) for x in tmp.read_text(encoding="utf-8").splitlines()]
    check(len(lines) == 5, f"una línea por consulta (5), también la fallida ({len(lines)})")
    last = lines[-1]
    check(last["cost_usd"] and last["embedding_tokens"] == 10 and last["price_input_per_1m"] == 0.75,
          "la línea trae costo (LLM + embedding) y los precios usados")
    check(any(x["success"] is False and x["error"] == "GenerationError" for x in lines),
          "la consulta fallida también quedó registrada")

    print("\nTodos los checks OK" if not _fallas else f"\n{_fallas} checks fallaron")
    return 1 if _fallas else 0


if __name__ == "__main__":
    from src.console import use_utf8_output

    use_utf8_output()
    sys.exit(main())
