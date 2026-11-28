"""Prueba de humo: verifica la API key y muestra qué es un embedding.

Uso, desde la raíz del repo:
    python scripts/hello_embeddings.py

Qué muestra:
  1. Cada frase se convierte en un vector de 1536 números (su "significado" en coordenadas).
  2. La similitud coseno entre vectores mide qué tan parecido es el significado:
     A y B dicen lo mismo con palabras distintas → deberían quedar MÁS cerca que A y C.
  3. Si los vectores vienen normalizados (norma 1), el coseno es simplemente el producto punto.
"""

import os
import sys

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

PRECIO_POR_1M = 0.02  # USD, text-embedding-3-small (verificado 2026-11-28)

FRASES = {
    "A": "¿Cuántos días de vacaciones me corresponden por año?",
    "B": "¿Cuánto tiempo libre pago tengo anualmente?",  # mismo sentido, casi sin palabras en común
    "C": "Se me rompió la notebook, ¿a quién le aviso?",  # otro tema
}


def coseno(u: np.ndarray, v: np.ndarray) -> float:
    """cos(θ) = (u · v) / (|u| |v|). 1 = misma dirección, 0 = sin relación."""
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))


def main() -> int:
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: falta OPENAI_API_KEY en el .env (copiá .env.example).", file=sys.stderr)
        return 1
    modelo = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

    # Una sola request para las 3 frases: la API acepta una lista y devuelve un vector por texto.
    resp = OpenAI().embeddings.create(model=modelo, input=list(FRASES.values()))
    vectores = {k: np.array(d.embedding) for k, d in zip(FRASES, resp.data)}

    print(f"Modelo: {modelo}")
    for k, texto in FRASES.items():
        v = vectores[k]
        print(f"  {k}: {texto}")
        print(f"     dimensiones={len(v)}  norma={np.linalg.norm(v):.4f}  primeros valores={np.round(v[:4], 4)}")

    print("\nSimilitud coseno:")
    for a, b in (("A", "B"), ("A", "C"), ("B", "C")):
        print(f"  {a}-{b}: {coseno(vectores[a], vectores[b]):.3f}")

    tokens = resp.usage.total_tokens
    print(f"\nTokens: {tokens}  costo: USD {tokens * PRECIO_POR_1M / 1_000_000:.8f}")

    ok = coseno(vectores["A"], vectores["B"]) > coseno(vectores["A"], vectores["C"])
    print("OK: A y B (mismo significado) quedan más cerca que A y C" if ok
          else "ATENCIÓN: A-C quedó más cerca que A-B")
    return 0 if ok else 1


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")  # mismo arreglo que en el M1
    sys.exit(main())
