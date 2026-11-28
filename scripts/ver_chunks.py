"""Muestra los chunks de una estrategia para leerlos a ojo (sin API, sin costo).

Uso, desde la raíz del repo:
    python -m scripts.ver_chunks --strategy section
    python -m scripts.ver_chunks --strategy fixed
    python -m scripts.ver_chunks --strategy fixed --size 120 --overlap 30   # probar otros valores
    python -m scripts.ver_chunks --strategy fixed --doc hr_policies.md      # un solo documento
    python -m scripts.ver_chunks --strategy fixed --resumen                 # solo los números

Qué mirar: chunks que no se entienden solos, listas cortadas, chunks que mezclan dos temas, y las
"líneas partidas" del resumen (un dato que no quedó entero en ningún chunk).
"""

import argparse
import statistics

from ingest.chunking import (
    FIXED_OVERLAP, FIXED_SIZE, STRATEGIES, build_chunks, load_corpus, split_lines,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Ver los chunks de una estrategia.")
    parser.add_argument("--strategy", required=True, choices=STRATEGIES)
    parser.add_argument("--size", type=int, help=f"solo fixed (por defecto {FIXED_SIZE})")
    parser.add_argument("--overlap", type=int, help=f"solo fixed (por defecto {FIXED_OVERLAP})")
    parser.add_argument("--doc", help="mostrar un solo documento, ej. hr_policies.md")
    parser.add_argument("--resumen", action="store_true", help="no imprimir el contenido")
    args = parser.parse_args()

    params = {k: v for k, v in (("size", args.size), ("overlap", args.overlap)) if v is not None}
    if params and args.strategy != "fixed":
        parser.error("--size y --overlap solo aplican a --strategy fixed")

    docs = load_corpus()
    if args.doc:
        docs = [d for d in docs if d.source == args.doc]
        if not docs:
            parser.error(f"no existe el documento {args.doc}")
    chunks = build_chunks(args.strategy, docs, **params)

    if not args.resumen:
        for c in chunks:
            print(f"{'─' * 100}\n[{c.chunk_id}]  {c.n_tokens} tokens  ·  sección: {c.section}")
            print(c.content)
        print("─" * 100)

    tokens = [c.n_tokens for c in chunks]
    print(f"\nEstrategia: {args.strategy} {params or ''}")
    print(f"Chunks: {len(chunks)}  ·  tokens por chunk: min {min(tokens)} · "
          f"promedio {statistics.mean(tokens):.0f} · max {max(tokens)}")
    for d in docs:
        partidas = split_lines(d, chunks)
        print(f"  {d.source}: {sum(c.source == d.source for c in chunks)} chunks, "
              f"{len(partidas)} líneas partidas")
        for linea in partidas:
            print(f"      ✂ {linea[:90]}{'…' if len(linea) > 90 else ''}")
    return 0


if __name__ == "__main__":
    import sys

    from src.console import use_utf8_output

    use_utf8_output()
    sys.exit(main())
