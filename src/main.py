"""CLI de Nubbix Assist: pregunta → JSON {user_question, system_answer, chunks_related}.

Uso, desde la raíz del repo (requiere haber corrido la ingesta):
    python -m src.main "¿Con cuánta anticipación pido las vacaciones?"
    python -m src.main "¿Para qué es #it-ops?" --strategy fixed --mode bm25 --k 3

stdout: solo el JSON (consumible por otro sistema sin transformaciones). Avisos y errores: stderr.
"""

import argparse
import sys

from dotenv import load_dotenv

from ingest.chunking import INDEXES
from src.llm import ProviderError
from src.rag import DEFAULT_INDEX, DEFAULT_K, DEFAULT_MODE, GenerationError, answer_question
from src.retriever import MODES, Retriever
from src.vectorstore import EmbeddingModelMismatchError, IndexNotFoundError


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Nubbix Assist: responde con citas a la documentación.")
    parser.add_argument("question", help="Pregunta del empleado, entre comillas.")
    parser.add_argument("--strategy", default=DEFAULT_INDEX, choices=list(INDEXES),
                        help=f"Índice a consultar (por defecto: {DEFAULT_INDEX}).")
    parser.add_argument("--mode", default=DEFAULT_MODE, choices=MODES,
                        help=f"Búsqueda (por defecto: {DEFAULT_MODE}).")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help=f"Chunks recuperados (por defecto: {DEFAULT_K}).")
    args = parser.parse_args()

    question = args.question.strip()
    if not question:
        print("ERROR: la pregunta está vacía.", file=sys.stderr)
        return 1
    try:
        run = answer_question(question, Retriever(args.strategy), k=args.k, mode=args.mode)
    except (IndexNotFoundError, EmbeddingModelMismatchError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    except GenerationError as e:
        print(f"ERROR: {e}\nÚltima respuesta del modelo:\n{e.last_raw}", file=sys.stderr)
        return 1
    except ProviderError as e:
        print(f"ERROR del proveedor: {e}", file=sys.stderr)
        return 1

    print(run.response.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    from src.console import use_utf8_output

    use_utf8_output()
    sys.exit(main())
