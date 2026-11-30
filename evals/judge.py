"""LLM-as-judge: groundedness (¿lo que dice se sostiene en los chunks citados?) y correctitud
(¿responde lo esperado?). Los prompts viven en prompts/judge_*.yaml.

El juez es OTRO modelo que el generador (gpt-6-luna vs gpt-5.4-mini): un modelo tiende a aprobar
sus propias respuestas (sesgo de autoevaluación). gpt-6-luna no acepta `temperature`; se usa
reasoning effort "low" (algo de razonamiento ayuda a descomponer afirmaciones).
"""

import os

from pydantic import BaseModel, ConfigDict, ValidationError

from src.llm import DEFAULT_JUDGE_MODEL, CallStats, LLMProvider, call_with_backoff, get_provider
from src.prompts import load_prompt

JUDGE_EFFORT = "low"
JUDGE_MAX_OUTPUT_TOKENS = 2000
JUDGE_ATTEMPTS = 2


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim: str
    supported: bool
    evidence: str


class GroundednessVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claims: list[Claim]
    notes: str

    @property
    def score(self) -> float | None:
        """Fracción de afirmaciones respaldadas (None si la respuesta no tiene afirmaciones)."""
        return sum(c.supported for c in self.claims) / len(self.claims) if self.claims else None


class CorrectnessVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: str  # correct | partial | incorrect
    reason: str


def _schema(name: str, model: type[BaseModel]) -> dict:
    schema = model.model_json_schema()
    if name == "correctness":
        schema["properties"]["verdict"] = {"type": "string", "enum": ["correct", "partial", "incorrect"]}
    _strict(schema)
    return {"name": f"judge_{name}", "schema": schema}


def _strict(node):
    """Structured outputs strict: additionalProperties false y todos los campos requeridos."""
    if isinstance(node, dict):
        node.pop("title", None)
        if node.get("type") == "object":
            node["additionalProperties"] = False
            node["required"] = list(node.get("properties", {}))
        for v in node.values():
            _strict(v)
    elif isinstance(node, list):
        for v in node:
            _strict(v)


class Judge:
    def __init__(self, provider: LLMProvider | None = None):
        self.provider = provider or get_provider(os.getenv("OPENAI_JUDGE_MODEL", DEFAULT_JUDGE_MODEL))
        self.stats = CallStats()
        self._g_prompt = load_prompt("judge_groundedness_v1")
        self._c_prompt = load_prompt("judge_correctness_v1")
        self._g_schema = _schema("groundedness", GroundednessVerdict)
        self._c_schema = _schema("correctness", CorrectnessVerdict)

    def _ask(self, prompt, schema, model: type[BaseModel], **fields):
        messages = [{"role": "system", "content": prompt.render_system()},
                    {"role": "user", "content": prompt.render_user(**fields)}]
        last = None
        for _ in range(JUDGE_ATTEMPTS):
            raw = call_with_backoff(self.provider, messages, self.stats, reasoning_effort=JUDGE_EFFORT,
                                    max_output_tokens=JUDGE_MAX_OUTPUT_TOKENS, json_schema=schema).text
            try:
                return model.model_validate_json(raw)
            except ValidationError as e:
                last = e
        raise RuntimeError(f"El juez no devolvió JSON válido: {last}")

    def groundedness(self, question: str, answer: str, cited: list[tuple[str, str]]) -> GroundednessVerdict:
        """`cited`: [(chunk_id, contenido)] de los chunks que la respuesta cita."""
        context = "\n\n---\n\n".join(f"[{i}]\n{c}" for i, c in cited) or "(la respuesta no cita fragmentos)"
        return self._ask(self._g_prompt, self._g_schema, GroundednessVerdict,
                         context=context, question=question, answer=answer)

    def correctness(self, question: str, expected_answer: str, answer: str) -> CorrectnessVerdict:
        return self._ask(self._c_prompt, self._c_schema, CorrectnessVerdict,
                         question=question, expected_answer=expected_answer, answer=answer)
