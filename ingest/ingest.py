"""Ingesta: corpus → chunks → embeddings → Chroma. Construye el índice de cero, por estrategia.

Uso, desde la raíz del repo:
    python -m ingest.ingest --strategy section
    python -m ingest.ingest --strategy fixed
    python -m ingest.ingest --strategy all          # las dos

Cada corrida BORRA y reconstruye la colección de esa estrategia (nunca quedan chunks viejos).
La consulta solo lee el índice: no hace falta volver a correr esto salvo que cambie el corpus,
la estrategia o el modelo de embeddings.
"""

import argparse
import sys
import time
from datetime import datetime, timezone

from dotenv import load_dotenv

from ingest.chunking import (
    FIXED_OVERLAP, FIXED_SIZE, SECTION_MAX_TOKENS, STRATEGIES, build_chunks, load_corpus,
)
from src.embeddings import embed, embedding_model
from src.vectorstore import VectorStore

# Parámetros de cada estrategia: se pasan a build_chunks y quedan registrados en el índice.
PARAMS = {
    "section": {"max_tokens": SECTION_MAX_TOKENS},
    "fixed": {"size": FIXED_SIZE, "overlap": FIXED_OVERLAP},
}


def ingest(strategy: str) -> dict:
    """Construye el índice de una estrategia y devuelve un resumen de lo que hizo."""
    t0 = time.perf_counter()
    docs = load_corpus()
    chunks = build_chunks(strategy, docs, **PARAMS[strategy])
    result = embed([c.content for c in chunks], model=embedding_model())

    info = {
        "strategy": strategy,
        "params": ", ".join(f"{k}={v}" for k, v in PARAMS[strategy].items()),
        "embedding_model": result.model,
        "dimensions": result.dimensions,
        "distance": "cosine",
        "n_chunks": len(chunks),
        "n_documents": len(docs),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    store = VectorStore(strategy)
    store.rebuild(chunks, result.vectors, info)

    return {**info, "stored": store.count(), "tokens": result.tokens,
            "cost_usd": result.cost_usd, "seconds": round(time.perf_counter() - t0, 2)}


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Construye el índice vectorial de una estrategia.")
    parser.add_argument("--strategy", required=True, choices=[*STRATEGIES, "all"])
    args = parser.parse_args()

    strategies = STRATEGIES if args.strategy == "all" else (args.strategy,)
    for s in strategies:
        r = ingest(s)
        print(f"[{s}] {r['n_documents']} documentos → {r['n_chunks']} chunks ({r['params']})")
        print(f"      embeddings: {r['embedding_model']}, {r['dimensions']} dims, "
              f"{r['tokens']} tokens, USD {r['cost_usd']:.6f}")
        print(f"      Chroma: colección {VectorStore(s).name}, {r['stored']} registros, "
              f"distancia {r['distance']}  ·  {r['seconds']} s")
        if r["stored"] != r["n_chunks"]:
            print(f"ERROR: se guardaron {r['stored']} de {r['n_chunks']} chunks", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    from src.console import use_utf8_output

    use_utf8_output()
    sys.exit(main())
