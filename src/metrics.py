"""Métricas por request (reutilizado del M1): costo estimado + registro append-only en JSONL.

Cada consulta agrega UNA línea a `data/metrics.jsonl` con tokens, latencia y los precios usados,
así el costo se puede recalcular a mano aunque los precios cambien. Novedad del M2: el costo
incluye el embedding de la pregunta, además de las llamadas al LLM.

Tokens cacheados: se registran pero se cobran a precio completo (estimación conservadora).
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.embeddings import PRICES_PER_1M as EMBEDDING_PRICES_PER_1M

ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = ROOT / "data" / "metrics.jsonl"  # los checks lo apuntan a un archivo temporal

# USD por 1M tokens, tier Standard (developers.openai.com/api/docs/pricing, verificado 2026-11-29).
PRICES = {
    "gpt-5.4-mini": {"input": 0.75, "output": 4.50},
    "gpt-6-luna": {"input": 0.10, "output": 0.50},
}


def llm_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Costo de una llamada. Modelo sin precio → None (no se inventa un número)."""
    p = PRICES.get(model)
    if p is None:
        print(f"[metrics] AVISO: sin precio para '{model}', costo no calculado.", file=sys.stderr)
        return None
    return round(input_tokens / 1e6 * p["input"] + output_tokens / 1e6 * p["output"], 8)


def embedding_cost(model: str, tokens: int) -> float | None:
    price = EMBEDDING_PRICES_PER_1M.get(model)
    return None if price is None else round(tokens / 1e6 * price, 10)


def log_request(record: dict) -> None:
    """Agrega una línea al JSONL. Si no se puede escribir, avisa pero no rompe la consulta."""
    line = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}
    try:
        METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with METRICS_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    except OSError as e:
        print(f"[metrics] AVISO: no se pudo escribir {METRICS_PATH}: {e}", file=sys.stderr)
