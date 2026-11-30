"""Métricas de retrieval (funciones puras, sin API): precision, recall, hit rate y MRR @k.

Para una pregunta con chunks esperados E y los k recuperados R (en orden):
  precision@k        = |R ∩ E| / k          ¿cuánto de lo que traje sirve?
  recall@k           = |R ∩ E| / |E|        ¿cuánto de lo esperado traje?
  evidence_recall@k  = frases de evidencia cubiertas por algún chunk de R / total de frases
  hit@k              = 1 si R ∩ E no es vacío (¿llegó al menos un chunk útil al LLM?)
  MRR                = 1 / posición del primer chunk relevante (0 si no hay)

Por qué dos recalls: con overlap, una misma frase puede estar entera en DOS chunks de fixed; recall
pide los dos, evidence_recall se conforma con uno (que es lo que necesita el LLM para responder).
Ojo con precision@k: si una pregunta tiene 1 chunk esperado y k=5, el techo es 0.20 aunque el
sistema sea perfecto. Hay que leerla junto con recall, hit y MRR.
"""

from statistics import mean


def retrieval_metrics(retrieved: list[str], expected: list[str], evidence_sets: list[set[str]], k: int) -> dict:
    top = retrieved[:k]
    expected_set = set(expected)
    hits = [i for i in top if i in expected_set]
    first = next((pos for pos, i in enumerate(top, 1) if i in expected_set), None)
    return {
        "precision": len(hits) / k,
        "recall": len(set(hits)) / len(expected_set) if expected_set else 0.0,
        "evidence_recall": (sum(bool(s & set(top)) for s in evidence_sets) / len(evidence_sets)
                            if evidence_sets else 0.0),
        "hit": 1.0 if hits else 0.0,
        "mrr": 1.0 / first if first else 0.0,
    }


def average(rows: list[dict], keys=("precision", "recall", "evidence_recall", "hit", "mrr")) -> dict:
    return {key: round(mean(r[key] for r in rows), 3) for key in keys} if rows else {}
