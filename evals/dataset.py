"""Golden dataset: carga, validación y etiquetado de chunks esperados por estrategia.

Cada pregunta trae su EVIDENCIA: frases exactas del corpus que la responden (las revisa una
persona). Los chunks esperados se derivan de esa evidencia para cada índice, así las estrategias
se comparan con la misma etiqueta y la misma fórmula:

  - un chunk es relevante para una frase si la contiene ENTERA;
  - si ningún chunk la contiene entera (quedó partida por el tamaño fijo), son relevantes los que
    tienen al menos la mitad de la frase; y si tampoco hay, el que tenga la mayor parte.

Uso, desde la raíz del repo:
    python -m evals.dataset            # valida y muestra un resumen
    python -m evals.dataset --label    # además reescribe expected_chunks en dataset.jsonl
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ingest.chunking import INDEXES, Chunk, Document, build_index_chunks, load_corpus

DATASET_PATH = Path(__file__).resolve().parent / "dataset.jsonl"
TYPES = ("directa", "sinonimo", "termino_exacto", "cruce", "distractor", "parcial", "fuera_de_alcance")


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    type: str
    in_scope: bool
    question: str = Field(min_length=5)
    expected_answer: str
    evidence: list[str]
    expected_chunks: dict[str, list[str]] = {}  # índice → chunk_ids (lo completa --label)
    notes: str = ""

    @model_validator(mode="after")
    def _coherente(self):
        if self.type not in TYPES:
            raise ValueError(f"tipo desconocido {self.type!r}")
        if self.in_scope != bool(self.evidence):
            raise ValueError("in_scope=true requiere evidencia; fuera de alcance no lleva evidencia")
        if (self.type == "fuera_de_alcance") == self.in_scope:
            raise ValueError("type fuera_de_alcance ⇔ in_scope=false")
        return self


def load_dataset(path: Path = DATASET_PATH) -> list[EvalCase]:
    cases = [EvalCase.model_validate_json(line)
             for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    dupes = [i for i, n in Counter(c.id for c in cases).items() if n > 1]
    if dupes:
        raise ValueError(f"ids repetidos en el dataset: {dupes}")
    return cases


def locate(snippet: str, docs: list[Document]) -> tuple[str, int, int]:
    """(documento, inicio, fin) de la frase en el corpus. Tiene que aparecer exactamente una vez."""
    hits = [(d.source, i) for d in docs for i in _find_all(d.text, snippet)]
    if len(hits) != 1:
        raise ValueError(f"la evidencia aparece {len(hits)} veces en el corpus (debe ser 1): {snippet!r}")
    source, start = hits[0]
    return source, start, start + len(snippet)


def _find_all(text: str, sub: str) -> list[int]:
    out, i = [], text.find(sub)
    while i != -1:
        out.append(i)
        i = text.find(sub, i + 1)
    return out


def relevant_chunks(span: tuple[str, int, int], chunks: list[Chunk]) -> list[str]:
    """Chunks relevantes para una frase de evidencia (regla en el docstring del módulo)."""
    source, a, b = span
    overlap = {c.chunk_id: max(0, min(b, c.end_char) - max(a, c.start_char))
               for c in chunks if c.source == source}
    full = [i for i, o in overlap.items() if o == b - a]
    if full:
        return full
    half = [i for i, o in overlap.items() if o >= (b - a) / 2]
    if half:
        return half
    best = max(overlap.values())
    return [i for i, o in overlap.items() if o == best and o > 0]


def evidence_labels(case: EvalCase, chunks: list[Chunk], docs: list[Document]) -> list[set[str]]:
    """Para cada frase de evidencia, el conjunto de chunks que la cubren."""
    return [set(relevant_chunks(locate(s, docs), chunks)) for s in case.evidence]


def label(cases: list[EvalCase], docs: list[Document]) -> list[EvalCase]:
    by_index = {name: build_index_chunks(name, docs) for name in INDEXES}
    labeled = []
    for c in cases:
        expected = {}
        for name, chunks in by_index.items():
            ids = set().union(*evidence_labels(c, chunks, docs)) if c.evidence else set()
            order = {ch.chunk_id: n for n, ch in enumerate(chunks)}
            expected[name] = sorted(ids, key=order.get)
        labeled.append(c.model_copy(update={"expected_chunks": expected}))
    return labeled


def main() -> int:
    parser = argparse.ArgumentParser(description="Valida (y etiqueta) el golden dataset.")
    parser.add_argument("--label", action="store_true", help="reescribir expected_chunks en el archivo")
    args = parser.parse_args()

    docs = load_corpus()
    cases = load_dataset()
    labeled = label(cases, docs)  # también valida que cada evidencia exista una sola vez
    print(f"{len(cases)} preguntas: {sum(c.in_scope for c in cases)} con respuesta, "
          f"{sum(not c.in_scope for c in cases)} fuera de alcance")
    for t, n in Counter(c.type for c in cases).items():
        print(f"  {t:17} {n}")
    for name in INDEXES:
        n = [len(c.expected_chunks[name]) for c in labeled if c.in_scope]
        print(f"  chunks esperados en {name:12}: {sum(n)} en total, {sum(n) / len(n):.2f} por pregunta")

    if args.label:
        DATASET_PATH.write_text(
            "".join(c.model_dump_json(exclude_defaults=False) + "\n" for c in labeled), encoding="utf-8")
        print(f"expected_chunks escritos en {DATASET_PATH.name}")
    elif any(c.expected_chunks != l.expected_chunks for c, l in zip(cases, labeled)):
        print("AVISO: expected_chunks desactualizados: corré con --label", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    from src.console import use_utf8_output

    use_utf8_output()
    sys.exit(main())
