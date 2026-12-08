import argparse
import json
import statistics
import time
from pathlib import Path

from dotenv import load_dotenv
from rag import RAG, ROOT, REFUSAL

DATASET = ROOT / "evaluation" / "dataset.json"


def normalize(text):
    return " ".join(text.casefold().split())


def matches(row, case):
    return (
        row["document"] == case["document"]
        and normalize(case["evidence"]) in normalize(row["text"])
    )


def percentile(values, p):
    values = sorted(values)
    if not values:
        return None
    index = (len(values) - 1) * p
    low = int(index)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (index - low)


def summarize(results):
    factual = [
        r for r in results
        if r["category"] == "factual"
    ]

    latencies = [r["retrieval_ms"] for r in factual]

    output = {
        "cases": len(factual),
        "top1": sum(r["top1"] for r in factual) / len(factual),
        "recall_at_3": sum(r["recall_at_3"] for r in factual) / len(factual),
        "mrr": statistics.mean(r["reciprocal_rank"] for r in factual),
        "mean_ms": statistics.mean(latencies),
        "median_ms": statistics.median(latencies),
        "p95_ms": percentile(latencies, 0.95),
    }

    for language in ("EN", "TA"):
        subset = [
            r for r in factual
            if r["language"] == language
        ]

        output[language + "_top1"] = (
            sum(r["top1"] for r in subset) / len(subset)
        )

        output[language + "_recall_at_3"] = (
            sum(r["recall_at_3"] for r in subset) / len(subset)
        )

    return output


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--live", action="store_true")
    parser.add_argument("--limit", type=int, default=5)

    args = parser.parse_args()

    load_dotenv(ROOT / ".env")

    cases = json.loads(DATASET.read_text(encoding="utf-8"))

    results = []
    summaries = []

    for size in (300, 800):
        engine = RAG(size)

        # Exclude model warm-up from retrieval timing.
        engine.retrieve("Initialization query", "dense")

        for mode in ("dense", "hybrid"):
            engine.retrieve.cache_clear()

            group = []

            for case in cases:
                if case["category"] != "factual":
                    continue

                started = time.perf_counter()

                rows = engine.retrieve(case["question"], mode)

                elapsed = (
                    time.perf_counter() - started
                ) * 1000

                ranks = [
                    i for i, row in enumerate(rows, 1)
                    if matches(row, case)
                ]

                rank = min(ranks) if ranks else None

                record = {
                    **case,
                    "size": size,
                    "mode": mode,
                    "top1": rank == 1,
                    "recall_at_3": rank is not None,
                    "reciprocal_rank": 1 / rank if rank else 0,
                    "retrieval_ms": round(elapsed, 3),
                    "retrieved_ids": [r["id"] for r in rows],
                    "answer_correct": None,
                }

                group.append(record)
                results.append(record)

            summary = {
                "size": size,
                "mode": mode,
                **summarize(group),
            }

            summaries.append(summary)

            print(f"\n=== {size} / {mode} ===")
            print(json.dumps(summary, indent=2))

    best = max(
        summaries,
        key=lambda s: (
            s["recall_at_3"],
            s["mrr"],
            -s["p95_ms"],
        ),
    )

    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)

    (docs / "evaluation.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    (docs / "evaluation_summary.json").write_text(
        json.dumps(
            {"configurations": summaries, "best": best},
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== BEST CONFIGURATION ON THIS DATASET ===")
    print(json.dumps(best, indent=2))

    if args.live:
        engine = RAG(best["size"])

        factual = [
            c for c in cases
            if c["category"] == "factual"
        ]

        negative = [
            c for c in cases
            if c["category"] != "factual"
        ]

        selected = factual[:args.limit] + negative
        live_results = []

        for case in selected:
            started = time.perf_counter()

            record = {
                **case,
                "answer_correct": None,
            }

            try:
                answer, sources = engine.ask(
                    case["question"],
                    best["mode"],
                )

                record.update({
                    "answer": answer,
                    "sources": sources,
                    "refused": answer == REFUSAL,
                    "citation_exact": bool(sources) and all(
                        s["quote"] in s["text"]
                        for s in sources
                    ),
                    "refusal_correct": (
                        (answer == REFUSAL)
                        == (case["document"] is None)
                    ),
                    "error": None,
                })

            except Exception as exc:
                record["error"] = type(exc).__name__

            record["seconds"] = round(
                time.perf_counter() - started, 3
            )

            live_results.append(record)

            (docs / "live_evaluation.json").write_text(
                json.dumps(
                    live_results,
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            print(
                case["id"],
                "Error:", record.get("error"),
                "Refused:", record.get("refused"),
            )

    print("\nEVALUATION COMPLETED")


if __name__ == "__main__":
    main()
