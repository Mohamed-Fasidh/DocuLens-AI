def main():
    import json
    import time
    import statistics
    from datetime import datetime, timezone
    from pathlib import Path

    from dotenv import load_dotenv
    from rag import RAG, ROOT, REFUSAL

    load_dotenv(ROOT / ".env")

    report = json.loads(
        (ROOT / "docs/evaluation_summary.json").read_text(
            encoding="utf-8"
        )
    )

    best = report["best"]
    size = best["size"]
    mode = best["mode"]

    print("Chunk size:", size)
    print("Retrieval:", mode)

    started = time.perf_counter()
    engine = RAG(size)
    engine.retrieve("Initialization query", "dense")
    startup = time.perf_counter() - started

    print(f"Initialization: {startup:.3f}s")

    dataset = json.loads(
        (ROOT / "evaluation/dataset.json").read_text(
            encoding="utf-8"
        )
    )

    selected = []

    for document in ("earth.txt", "mars.txt", "moon.txt"):
        selected.extend([
            row for row in dataset
            if row["document"] == document
            and row["language"] == "EN"
            and row["category"] == "factual"
        ][:3])

    selected.extend([
        row for row in dataset
        if row["language"] == "TA"
        and row["category"] == "factual"
    ])

    selected.extend([
        row for row in dataset
        if row["category"] != "factual"
    ])

    results = []
    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )
    run_dir = ROOT / "docs" / "acceptance_runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    output = run_dir / "acceptance_results.json"


    def save():
        output.write_text(
            json.dumps(
                results,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )


    print("\n=== END-TO-END ACCEPTANCE TESTS ===")
    print("Selected cases:", len(selected))

    for case in selected:
        started = time.perf_counter()

        record = {
            **case,
            "size": size,
            "mode": mode,
            "answer_correct": None,
        }

        try:
            answer, sources = engine.ask(
                case["question"], mode
            )

            refused = answer == REFUSAL

            exact = bool(sources) and all(
                source["quote"] in source["text"]
                for source in sources
            )

            expected_refusal = case["document"] is None

            source_match = any(
                source["document"] == case["document"]
                for source in sources
            )

            expected_evidence_found = any(
                case.get("evidence")
                and source["document"] == case["document"]
                and case["evidence"].casefold()
                    in source["text"].casefold()
                for source in sources
            )

            if expected_refusal:
                structural_pass = refused and not sources
            else:
                structural_pass = (
                    not refused and exact and source_match
                )

            record.update({
                "answer": answer,
                "sources": sources,
                "refused": refused,
                "citation_exact": exact,
                "source_match": source_match,
                "expected_evidence_found":
                    expected_evidence_found,
                "structural_pass": structural_pass,
                "error": None,
            })

        except Exception as exc:
            record.update({
                "structural_pass": False,
                "error": type(exc).__name__,
            })

        record["seconds"] = round(
            time.perf_counter() - started, 4
        )

        results.append(record)
        save()

        status = (
            "PASS" if record["structural_pass"]
            else "FAIL"
        )

        print(
            f'\n{case["id"]} | '
            f'{case["language"]} | '
            f'{case["category"]} | '
            f'{status} | '
            f'{record["seconds"]:.3f}s',
            flush=True,
        )

        print("Question:", case["question"])
        print("Answer:", record.get("answer", "Unavailable"))
        print("Error:", record.get("error"))

        if record.get("error") == "ProviderUnavailable":
            print("Stopping after provider outage.")
            break


    print("\n=== CACHE PERFORMANCE TEST ===")

    successful = next(
        (
            row for row in results
            if row["category"] == "factual"
            and row["structural_pass"]
        ),
        None,
    )

    cache_result = None

    if successful:
        question = successful["question"]

        started = time.perf_counter()
        answer, sources = engine.ask(question, mode)
        elapsed = time.perf_counter() - started

        cache_result = {
            "question": question,
            "original_seconds": successful["seconds"],
            "repeat_seconds": elapsed,
            "answer_unchanged":
                answer == successful["answer"],
            "sources_unchanged":
                sources == successful["sources"],
        }

        print(json.dumps(cache_result, indent=2))

    else:
        print("No successful factual answer available.")


    factual = [
        row for row in results
        if row["category"] == "factual"
    ]

    negative = [
        row for row in results
        if row["category"] != "factual"
    ]

    successful_times = [
        row["seconds"] for row in results
        if row["structural_pass"]
    ]

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "size": size,
            "mode": mode,
        },
        "initialization_seconds": startup,
        "planned_cases": len(selected),
        "executed_cases": len(results),
        "structural_passes": sum(
            row["structural_pass"] for row in results
        ),
        "factual_cases": len(factual),
        "factual_structural_passes": sum(
            row["structural_pass"] for row in factual
        ),
        "negative_cases": len(negative),
        "negative_passes": sum(
            row["structural_pass"] for row in negative
        ),
        "provider_errors": sum(
            bool(row.get("error")) for row in results
        ),
        "mean_successful_seconds": (
            statistics.mean(successful_times)
            if successful_times else None
        ),
        "cache": cache_result,
        "semantic_correctness": "Requires manual review",
    }

    (run_dir / "acceptance_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n=== ACCEPTANCE SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("\nEvidence:", output)
    print("ACCEPTANCE TESTING COMPLETED")


if __name__ == "__main__":
    main()
