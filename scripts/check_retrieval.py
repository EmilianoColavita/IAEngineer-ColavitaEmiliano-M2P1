"""Verificaciones de BM25, RRF y métricas de retrieval, sin API ni costo.

Uso, desde la raíz del repo:
    python -m scripts.check_retrieval
"""

import sys

from evals.metrics import retrieval_metrics
from src.bm25 import BM25, tokenize
from src.retriever import K_RRF, rrf

_fallas = 0


def check(cond: bool, msg: str) -> None:
    global _fallas
    print(f"{'OK  ' if cond else 'FAIL'}  {msg}")
    _fallas += not cond


def main() -> int:
    print("--- tokenizador ---")
    check("#it-ops" in tokenize("Avisá en el canal #it-ops."), "'#it-ops' queda como un solo token")
    check("$45,000" in tokenize("es de $45,000 ARS"), "los montos quedan enteros")
    check(tokenize("Vacaciones") == tokenize("vacaciones"), "sin distinguir mayúsculas")
    check(tokenize("contraseña") == ["contrasena"], "sin tildes ni eñes")
    check(tokenize("licencias vacaciones") == tokenize("licencia vacacion"),
          "plurales de palabras de más de 4 letras se igualan")
    check(tokenize("días") == ["dias"], "palabras cortas no se recortan ('días' ≠ 'día': limitación conocida)")
    check("de" not in tokenize("días de vacaciones"), "stopwords afuera")

    print("\n--- BM25 ---")
    ids = ["a", "b", "c"]
    texts = ["Notificar al canal #it-ops ante robo del equipo",
             "Los incidentes se reportan en #it-help",
             "El sueldo se paga el último día hábil"]
    bm = BM25(ids, texts)
    check(bm.search("¿para qué es #it-ops?", k=3)[0][0] == "a", "el término exacto gana")
    check(bm.search("haberes", k=3) == [], "sin coincidencias no devuelve nada (score 0 se descarta)")
    rare, common = BM25(["x", "y"], ["robo raro", "robo comun"]).idf["raro"], BM25(["x", "y"], ["robo raro", "robo comun"]).idf["robo"]
    check(rare > common > 0, "idf: un término raro pesa más que uno que está en todos")

    print("\n--- RRF ---")
    fused = dict(rrf([["a", "b", "c"], ["b", "c", "a"]]))
    check(max(fused, key=fused.get) == "b", "b (2.º y 1.º) le gana a a (1.º y 3.º)")
    check(abs(fused["b"] - (1 / (K_RRF + 2) + 1 / (K_RRF + 1))) < 1e-12, "fórmula 1/(k+posición) sumada")
    only_one = dict(rrf([["a"], ["z"]]))
    check(set(only_one) == {"a", "z"}, "un chunk que aparece en un solo buscador igual entra")

    print("\n--- métricas de retrieval ---")
    m = retrieval_metrics(["x", "a", "y"], ["a"], [{"a"}], k=3)
    check(m["hit"] == 1 and m["recall"] == 1 and abs(m["precision"] - 1 / 3) < 1e-9, "1 relevante de 3: P=1/3, R=1")
    check(m["mrr"] == 0.5, "relevante en la posición 2 → MRR 0.5")
    m = retrieval_metrics(["x", "y"], ["a", "b"], [{"a"}, {"b"}], k=2)
    check(m["hit"] == 0 and m["mrr"] == 0 and m["recall"] == 0, "sin relevantes: todo 0")
    m = retrieval_metrics(["a1", "x"], ["a1", "a2"], [{"a1", "a2"}], k=2)
    check(m["recall"] == 0.5 and m["evidence_recall"] == 1.0,
          "frase en 2 chunks (overlap): recall 0.5, evidence_recall 1 con uno solo")

    print("\nTodos los checks OK" if not _fallas else f"\n{_fallas} checks fallaron")
    return 1 if _fallas else 0


if __name__ == "__main__":
    from src.console import use_utf8_output

    use_utf8_output()
    sys.exit(main())
