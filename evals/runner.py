"""Suite de evals: retrieval y generación medidos POR SEPARADO, para cada estrategia de chunking.

Uso, desde la raíz del repo (requiere haber corrido la ingesta de los índices a medir):
    python evals/runner.py                          # todo: retrieval + generación
    python evals/runner.py --stage retrieval        # solo retrieval (casi gratis: 1 request de embeddings)
    python evals/runner.py --stage generation       # solo generación + juez (~USD 0.15)
    python evals/runner.py --stage retrieval --k 3  # otro top_k (el mismo para todas las estrategias)

Etapa 1 · Retrieval (sin LLM): para cada índice × modo de búsqueda (vector, bm25, hybrid),
  precision@k, recall@k, evidence_recall@k, hit@k y MRR contra los chunks esperados del golden.
  Mismo dataset, mismo k y misma fórmula para todas las estrategias.
Etapa 2 · Generación (búsqueda híbrida, top-k): respuesta del sistema + LLM-as-judge.
  - groundedness: fracción de afirmaciones respaldadas por los chunks CITADOS.
  - correctitud contra la respuesta esperada (para diagnosticar).
  - rechazo honesto (bonus): fuera de alcance → ¿rechazó? / con respuesta → ¿rechazó de más?
  - diagnóstico: una respuesta incorrecta ¿es falla de retrieval (el chunk no llegó) o de
    generación (llegó y el LLM respondió mal)?
Los resultados se guardan en evals/results/ (con el detalle caso por caso).
"""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from statistics import mean  # noqa: E402

from dotenv import load_dotenv  # noqa: E402

from evals.dataset import EvalCase, evidence_labels, load_dataset  # noqa: E402
from evals.judge import Judge  # noqa: E402
from evals.metrics import average, retrieval_metrics  # noqa: E402
from ingest.chunking import INDEXES, build_index_chunks, load_corpus  # noqa: E402
from src import metrics as cost_metrics  # noqa: E402
from src.embeddings import embed  # noqa: E402
from src.llm import ProviderError, get_provider  # noqa: E402
from src.rag import DEFAULT_K, DEFAULT_PROMPT, GenerationError, answer_question  # noqa: E402
from src.retriever import CANDIDATES, K_RRF, MODES, Retriever  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"
COMPARED = ("section", "fixed")  # la comparación del entregable; fixed_large es la variante
METRIC_KEYS = ("precision", "recall", "evidence_recall", "hit", "mrr")


# --- Etapa 1: retrieval ------------------------------------------------------------------


def run_retrieval(cases: list[EvalCase], indexes: list[str], k: int) -> dict:
    docs = load_corpus()
    in_scope = [c for c in cases if c.in_scope]
    vectors = embed([c.question for c in in_scope]).vectors  # una request; se reutiliza en todo
    out = {}
    for index in indexes:
        retriever = Retriever(index)
        chunks = build_index_chunks(index, docs)
        if {c.chunk_id for c in chunks} != set(retriever.by_id):
            raise RuntimeError(f"El índice '{index}' no coincide con el chunking actual: re-ingestá.")
        out[index] = {}
        for mode in MODES:
            rows = []
            for case, vector in zip(in_scope, vectors):
                got = [r.chunk.chunk_id for r in retriever.search(case.question, k=k, mode=mode, vector=vector)]
                m = retrieval_metrics(got, case.expected_chunks[index], evidence_labels(case, chunks, docs), k)
                rows.append({"id": case.id, "type": case.type, "retrieved": got,
                             "expected": case.expected_chunks[index], **m})
            types = sorted({r["type"] for r in rows})
            out[index][mode] = {
                "summary": average(rows),
                "by_type": {t: average([r for r in rows if r["type"] == t]) for t in types},
                "cases": rows,
            }
    return out


def print_retrieval(res: dict, k: int) -> None:
    print(f"\n## Retrieval @k={k} (preguntas con respuesta)\n")
    print("| Índice | Modo | Precision | Recall | Evidence recall | Hit rate | MRR |")
    print("|---|---|---|---|---|---|---|")
    for index, modes in res.items():
        for mode, r in modes.items():
            s = r["summary"]
            print(f"| {index} | {mode} | " + " | ".join(f"{s[m]:.3f}" for m in METRIC_KEYS) + " |")

    print(f"\n### Por tipo de pregunta (hybrid, hit@{k} / MRR)\n")
    indexes = list(res)
    types = list(res[indexes[0]]["hybrid"]["by_type"])
    print("| Tipo | " + " | ".join(indexes) + " |")
    print("|---|" + "---|" * len(indexes))
    for t in types:
        cells = [f"{res[i]['hybrid']['by_type'][t]['hit']:.2f} / {res[i]['hybrid']['by_type'][t]['mrr']:.2f}"
                 for i in indexes]
        print(f"| {t} | " + " | ".join(cells) + " |")

    print("\n### Rescates de la búsqueda híbrida (hit en un buscador y no en el otro)\n")
    for index, modes in res.items():
        vec = {r["id"]: r["hit"] for r in modes["vector"]["cases"]}
        lex = {r["id"]: r["hit"] for r in modes["bm25"]["cases"]}
        hyb = {r["id"]: r["hit"] for r in modes["hybrid"]["cases"]}
        solo_bm25 = [i for i in vec if lex[i] and not vec[i]]
        solo_vec = [i for i in vec if vec[i] and not lex[i]]
        print(f"- {index}: BM25 rescata {solo_bm25 or '—'} (híbrida: "
              f"{[i for i in solo_bm25 if hyb[i]] or '—'}); la vectorial rescata {solo_vec or '—'} "
              f"(híbrida: {[i for i in solo_vec if hyb[i]] or '—'}). Fallan las tres: "
              f"{[i for i in vec if not (vec[i] or lex[i] or hyb[i])] or '—'}")


# --- Etapa 2: generación -----------------------------------------------------------------


def run_generation(cases: list[EvalCase], indexes: list[str], k: int) -> dict:
    provider = get_provider()
    judge = Judge()
    out = {}
    for index in indexes:
        retriever = Retriever(index)
        rows = []
        judge_cost_before = (judge.stats.input_tokens, judge.stats.output_tokens)
        for case in cases:
            row = {"id": case.id, "type": case.type, "in_scope": case.in_scope}
            try:
                run = answer_question(case.question, retriever, k=k, mode="hybrid",
                                      provider=provider, source="eval")
            except GenerationError as e:
                row.update(error=str(e), answer=e.last_raw, refused=False, correctness="incorrect",
                           diagnosis="generacion")
                rows.append(row)
                print(f"  {index} {case.id}: ERROR {e}", file=sys.stderr)
                continue
            retrieved = [r.chunk.chunk_id for r in run.retrieved]
            hit = bool(set(retrieved) & set(case.expected_chunks.get(index, [])))
            row.update(answer=run.response.system_answer, refused=run.refused, retrieved=retrieved,
                       cited=[c.chunk_id for c in run.response.chunks_related], retrieval_hit=hit,
                       cost_usd=run.record["cost_usd"], latency_s=run.record["latency_s"])
            if not run.refused:
                g = judge.groundedness(case.question, run.response.system_answer,
                                       [(c.chunk_id, c.content) for c in run.response.chunks_related])
                row.update(groundedness=g.score, claims=[c.model_dump() for c in g.claims], judge_notes=g.notes)
            if case.in_scope:
                if run.refused:
                    row.update(correctness="incorrect", correctness_reason="rechazó una pregunta con respuesta")
                else:
                    c = judge.correctness(case.question, case.expected_answer, run.response.system_answer)
                    row.update(correctness=c.verdict, correctness_reason=c.reason)
                row["diagnosis"] = ("ok" if row["correctness"] == "correct"
                                    else "retrieval" if not hit else "generacion")
            rows.append(row)
            estado = ("rechazó" if run.refused else f"grounded={row.get('groundedness')}") + (
                f", {row['correctness']}" if case.in_scope else "")
            print(f"  {index} {case.id}: {estado}", file=sys.stderr)

        jin = judge.stats.input_tokens - judge_cost_before[0]
        jout = judge.stats.output_tokens - judge_cost_before[1]
        out[index] = {"summary": summarize_generation(rows, judge.provider.model, jin, jout), "cases": rows}
    return out


def summarize_generation(rows: list[dict], judge_model: str, judge_in: int, judge_out: int) -> dict:
    inscope = [r for r in rows if r["in_scope"]]
    oos = [r for r in rows if not r["in_scope"]]
    answered = [r for r in rows if not r.get("refused") and r.get("groundedness") is not None]
    verdicts = Counter(r.get("correctness") for r in inscope)
    diag = Counter(r.get("diagnosis") for r in inscope)
    return {
        "n": len(rows),
        "groundedness": round(mean(r["groundedness"] for r in answered), 3) if answered else None,
        "fully_grounded": round(sum(r["groundedness"] == 1.0 for r in answered) / len(answered), 3) if answered else None,
        "correct": round(verdicts["correct"] / len(inscope), 3),
        "partial": round(verdicts["partial"] / len(inscope), 3),
        "incorrect": round(verdicts["incorrect"] / len(inscope), 3),
        "false_refusals": sum(bool(r.get("refused")) for r in inscope),
        "refusal_accuracy": round(sum(bool(r.get("refused")) for r in oos) / len(oos), 3) if oos else None,
        # Fuera de alcance sin inventar: rechazó, o respondió solo cosas respaldadas (ej. "la
        # documentación no menciona el aguinaldo; solo los bonos de junio y diciembre [cita]").
        "oos_no_hallucination": (round(sum(bool(r.get("refused")) or r.get("groundedness") == 1.0
                                           for r in oos) / len(oos), 3) if oos else None),
        "diagnosis": {"ok": diag["ok"], "retrieval": diag["retrieval"], "generacion": diag["generacion"]},
        "system_cost_usd": round(sum(r.get("cost_usd") or 0 for r in rows), 5),
        "judge_cost_usd": round((cost_metrics.llm_cost(judge_model, judge_in, judge_out) or 0)
                                if judge_model else 0, 5),
        "latency_mean_s": round(mean(r["latency_s"] for r in rows if "latency_s" in r), 2),
    }


def print_generation(res: dict, k: int) -> None:
    print(f"\n## Generación (hybrid, top-{k}) + LLM-as-judge\n")
    print("| Índice | Groundedness | 100% grounded | Correctas | Parciales | Incorrectas | "
          "Rechazo exacto (fuera de alcance) | Fuera de alcance sin inventar | Rechazos de más | "
          "Costo sistema | Latencia |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for index, r in res.items():
        s = r["summary"]
        print(f"| {index} | {s['groundedness']} | {s['fully_grounded']:.0%} | {s['correct']:.0%} | "
              f"{s['partial']:.0%} | {s['incorrect']:.0%} | {s['refusal_accuracy']:.0%} | "
              f"{s['oos_no_hallucination']:.0%} | "
              f"{s['false_refusals']} | USD {s['system_cost_usd']:.4f} | {s['latency_mean_s']} s |")
    print("\n### Diagnóstico de las respuestas no correctas (¿falló retrieval o generación?)\n")
    for index, r in res.items():
        d = r["summary"]["diagnosis"]
        malas = [(c["id"], c["diagnosis"], c.get("correctness")) for c in r["cases"]
                 if c["in_scope"] and c.get("diagnosis") != "ok"]
        print(f"- {index}: ok {d['ok']} · falla de retrieval {d['retrieval']} · falla de generación "
              f"{d['generacion']} → {malas or '—'}")
        no_grounded = [(c["id"], c["groundedness"]) for c in r["cases"]
                       if c.get("groundedness") is not None and c["groundedness"] < 1]
        print(f"  respuestas con afirmaciones sin respaldo: {no_grounded or '—'}")


# --- CLI ---------------------------------------------------------------------------------


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Evals de retrieval y generación por estrategia.")
    parser.add_argument("--stage", default="all", choices=("retrieval", "generation", "all"))
    parser.add_argument("--strategy", default="all", choices=[*INDEXES, "all"],
                        help="índice a medir; 'all' = los tres en retrieval, section y fixed en generación")
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--report", metavar="ARCHIVO",
                        help="re-imprimir (y recalcular resúmenes de) un resultado guardado, sin API")
    args = parser.parse_args()

    if args.report:
        path = RESULTS_DIR / Path(args.report).name
        saved = json.loads(path.read_text(encoding="utf-8"))
        if "retrieval" in saved:
            print_retrieval(saved["retrieval"], saved["meta"]["k"])
        if "generation" in saved:
            for r in saved["generation"].values():
                old = r["summary"]
                r["summary"] = {**summarize_generation(r["cases"], "", 0, 0),
                                "judge_cost_usd": old["judge_cost_usd"]}
            print_generation(saved["generation"], saved["meta"]["k"])
            path.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0

    cases = load_dataset()
    if any(c.in_scope and not c.expected_chunks for c in cases):
        print("ERROR: faltan expected_chunks: corré python -m evals.dataset --label", file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    meta = {"dataset": len(cases), "k": args.k, "prompt": DEFAULT_PROMPT, "rrf_k": K_RRF,
            "candidates": CANDIDATES, "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    results: dict = {"meta": meta}
    try:
        if args.stage in ("retrieval", "all"):
            indexes = list(INDEXES) if args.strategy == "all" else [args.strategy]
            results["retrieval"] = run_retrieval(cases, indexes, args.k)
            print_retrieval(results["retrieval"], args.k)
        if args.stage in ("generation", "all"):
            indexes = list(COMPARED) if args.strategy == "all" else [args.strategy]
            meta["llm_model"] = get_provider().model
            meta["judge_model"] = Judge().provider.model
            results["generation"] = run_generation(cases, indexes, args.k)
            print_generation(results["generation"], args.k)
    except ProviderError as e:
        print(f"ERROR del proveedor, corrida abortada: {e}", file=sys.stderr)
        return 1

    meta["seconds"] = round(time.perf_counter() - t0, 1)
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    path = RESULTS_DIR / f"{stamp}_{args.stage}_k{args.k}.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nResultados guardados en evals/results/{path.name} ({meta['seconds']} s)")
    return 0


if __name__ == "__main__":
    from src.console import use_utf8_output

    use_utf8_output()
    sys.exit(main())
