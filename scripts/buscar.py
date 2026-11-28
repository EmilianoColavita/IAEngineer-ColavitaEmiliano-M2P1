"""Búsqueda SOLO vectorial (sin LLM), para comprobar que el índice tiene sentido.

Uso, desde la raíz del repo (requiere haber corrido la ingesta):
    python -m scripts.buscar "¿cuándo cobro el sueldo?"
    python -m scripts.buscar "¿cuándo cobro el sueldo?" --strategy fixed --k 5
    python -m scripts.buscar "¿cuándo cobro el sueldo?" --strategy all     # las dos, una debajo de otra

Cuesta un embedding de la pregunta (fracciones de centavo). No re-indexa nada.
"""

import argparse
import sys

from dotenv import load_dotenv

from ingest.chunking import STRATEGIES
from src.embeddings import embed, embedding_model
from src.vectorstore import EmbeddingModelMismatchError, IndexNotFoundError, VectorStore


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Búsqueda vectorial sobre el índice.")
    parser.add_argument("pregunta")
    parser.add_argument("--strategy", default="section", choices=[*STRATEGIES, "all"])
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()

    model = embedding_model()
    vector = embed([args.pregunta], model=model).vectors[0]  # una sola vez, sirve para las dos

    for s in STRATEGIES if args.strategy == "all" else (args.strategy,):
        store = VectorStore(s)
        try:
            store.check_model(model)
            results = store.search(vector, k=args.k)
        except (IndexNotFoundError, EmbeddingModelMismatchError) as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
        print(f"\n=== {s} (top {args.k}) — {args.pregunta}")
        for i, r in enumerate(results, 1):
            texto = " ".join(r.chunk.content.split())
            print(f"{i}. {r.score:.3f}  [{r.chunk.chunk_id}]")
            print(f"   {texto[:160]}{'…' if len(texto) > 160 else ''}")
    return 0


if __name__ == "__main__":
    from src.console import use_utf8_output

    use_utf8_output()
    sys.exit(main())
