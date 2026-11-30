"""Cliente LLM (reutilizado y adaptado del M1): abstracción + adaptador OpenAI + backoff.

La lógica de negocio (src/rag.py, evals) solo conoce `LLMProvider`, `LLMResult` y los errores de
este módulo. Cambios respecto del M1:
  - Solo OpenAI (el M2 no exige dos proveedores); la abstracción queda para sumar otro.
  - Salida estructurada opcional (`json_schema`): la API garantiza JSON con esa forma.
  - `temperature` opcional: algunos modelos (gpt-6-luna) la rechazan; para esos se usa
    `reasoning_effort`.
  - El backoff (antes en triage.py) vive acá, junto al cliente, porque lo usan generación y juez.
"""

import os
import random
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import httpx
import httpx2

DEFAULT_MODEL = "gpt-5.4-mini"  # generación (gpt-5.4-nano figura Deprecated, verificado 2026-11-29)
DEFAULT_JUDGE_MODEL = "gpt-6-luna"  # juez: otra familia que el generador (evita autoevaluación)

REQUEST_TIMEOUT_S = 60
MAX_API_RETRIES = 3  # backoff: espera 1s, 2s, 4s... (tope 20s) + jitter
BACKOFF_BASE_S = 1.0
BACKOFF_MAX_S = 20.0
_sleep = time.sleep  # los checks lo reemplazan para no esperar de verdad
_NETWORK_ERRORS = (httpx.TransportError, httpx2.TransportError)


@dataclass
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int  # incluye tokens de razonamiento: se cobran como output
    cached_input_tokens: int = 0


class ProviderError(Exception):
    """Error que NO tiene sentido reintentar (key inválida, sin saldo, parámetro no soportado)."""


class RetryableError(ProviderError):
    """Error transitorio (rate limit, 5xx, timeout, red): vale la pena esperar y reintentar."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class LLMProvider(ABC):
    name: str
    model: str

    @abstractmethod
    def generate(self, messages: list[dict], *, max_output_tokens: int,
                 temperature: float | None = None, reasoning_effort: str | None = None,
                 json_schema: dict | None = None) -> LLMResult:
        """`messages`: [{"role": "system"|"user"|"assistant", "content": str}].

        `json_schema`: {"name": ..., "schema": {...}} → la respuesta es JSON con esa forma.
        Lanza RetryableError ante fallas transitorias y ProviderError ante el resto.
        """


def _retry_after(headers) -> float | None:
    try:
        return float(headers.get("retry-after")) if headers is not None else None
    except (TypeError, ValueError):
        return None


class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(self, model: str | None = None):
        from openai import OpenAI

        if not os.getenv("OPENAI_API_KEY"):
            raise ProviderError("Falta OPENAI_API_KEY en el .env")
        self.model = model or os.getenv("OPENAI_MODEL", DEFAULT_MODEL)
        # max_retries=0: un solo backoff, explícito y medido (el de call_with_backoff).
        self._client = OpenAI(max_retries=0, timeout=REQUEST_TIMEOUT_S)

    def generate(self, messages, *, max_output_tokens, temperature=None, reasoning_effort=None,
                 json_schema=None) -> LLMResult:
        import openai

        kwargs: dict = {"model": self.model, "input": messages, "max_output_tokens": max_output_tokens}
        if temperature is not None:
            kwargs["temperature"] = temperature
        if reasoning_effort is not None:
            kwargs["reasoning"] = {"effort": reasoning_effort}
        if json_schema is not None:
            kwargs["text"] = {"format": {"type": "json_schema", "strict": True, **json_schema}}
        try:
            response = self._client.responses.create(**kwargs)
        except openai.RateLimitError as e:
            if e.code == "insufficient_quota":  # 429 sin saldo: esperar no lo arregla
                raise ProviderError(f"OpenAI sin saldo (insufficient_quota): {e.message}") from e
            raise RetryableError(f"OpenAI rate limit: {e.message}", _retry_after(e.response.headers)) from e
        except openai.InternalServerError as e:
            raise RetryableError(f"OpenAI error del servidor {e.status_code}") from e
        except openai.APIConnectionError as e:
            raise RetryableError(f"OpenAI conexión/timeout: {type(e).__name__}") from e
        except openai.APIStatusError as e:
            raise ProviderError(f"OpenAI error {e.status_code}: {e.message}") from e
        except _NETWORK_ERRORS as e:
            raise RetryableError(f"OpenAI error de red: {type(e).__name__}") from e

        usage = response.usage
        details = usage.input_tokens_details
        return LLMResult(
            text=response.output_text or "",
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cached_input_tokens=(details.cached_tokens or 0) if details else 0,
        )


def get_provider(model: str | None = None) -> LLMProvider:
    return OpenAIProvider(model=model)


@dataclass
class CallStats:
    """Acumulado de todas las llamadas de un request (reintentos incluidos): todo se paga."""

    calls: int = 0
    api_retries: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    models: set = field(default_factory=set)

    def add(self, result: LLMResult, model: str) -> None:
        self.calls += 1
        self.input_tokens += result.input_tokens
        self.output_tokens += result.output_tokens
        self.cached_input_tokens += result.cached_input_tokens
        self.models.add(model)


def backoff_delay(retry_number: int, retry_after: float | None = None) -> float:
    """Respeta Retry-After si la API lo informó; si no, exponencial con tope + jitter."""
    if retry_after is not None:
        return min(retry_after, BACKOFF_MAX_S)
    delay = min(BACKOFF_BASE_S * 2**retry_number, BACKOFF_MAX_S)
    return delay + random.uniform(0, delay / 2)


def call_with_backoff(provider: LLMProvider, messages: list[dict], stats: CallStats, **kwargs) -> LLMResult:
    """Llama al proveedor; ante errores transitorios espera y reintenta. ProviderError se propaga."""
    for retry_number in range(MAX_API_RETRIES + 1):
        try:
            result = provider.generate(messages, **kwargs)
            stats.add(result, provider.model)
            return result
        except RetryableError as e:
            if retry_number == MAX_API_RETRIES:
                raise
            delay = backoff_delay(retry_number, e.retry_after)
            stats.api_retries += 1
            print(f"[backoff] {e} → reintento {retry_number + 1}/{MAX_API_RETRIES} en {delay:.1f}s",
                  file=sys.stderr)
            _sleep(delay)
    raise AssertionError("inalcanzable")
