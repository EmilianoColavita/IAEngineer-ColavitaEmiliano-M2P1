"""Contratos de salida (Pydantic), como el TriageResponse del M1.

AssistantResponse es el JSON que devuelve el sistema: {user_question, system_answer,
chunks_related}. LLMAnswer es lo que se le pide al LLM (y se valida antes de armar la salida).
"""

from pydantic import BaseModel, ConfigDict, Field


class ChunkRef(BaseModel):
    """Un chunk citado: identificable y rastreable hasta su documento de origen."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str  # hr_policies.md#licencias-y-vacaciones#0
    source: str  # documento de origen
    section: str
    content: str
    score: float  # score del modo de búsqueda usado (hybrid: RRF; vector: coseno; bm25: BM25)
    vector_score: float | None = None  # similitud coseno, si el chunk vino de la búsqueda vectorial
    bm25_score: float | None = None


class AssistantResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_question: str
    system_answer: str
    chunks_related: list[ChunkRef]  # solo los chunks CITADOS en la respuesta (vacío si rechaza)


class LLMAnswer(BaseModel):
    """Salida del LLM de generación (se le exige este JSON con structured outputs)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    answer: str = Field(min_length=1)
    cited_chunk_ids: list[str]


# JSON Schema para structured outputs de OpenAI (strict: todos los campos requeridos, sin extras).
LLM_ANSWER_SCHEMA = {
    "name": "nubbix_answer",
    "schema": {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "cited_chunk_ids": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["answer", "cited_chunk_ids"],
        "additionalProperties": False,
    },
}
