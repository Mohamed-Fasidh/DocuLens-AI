import json
import time
import statistics
from pathlib import Path
from datetime import datetime, timezone

from dotenv import load_dotenv
from rag import RAG, REFUSAL

ROOT = Path(__file__).resolve().parents[1]


def save(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )


def normalize(text):
    return " ".join(str(text).casefold().split())


def main():
    load_dotenv(ROOT / ".env")

    dataset = json.loads(
        (ROOT / "evaluation" / "dataset.json").read_text(
            encoding="utf-8"
        )
    )

    selected = []

    for document in ("earth.txt", "mars.txt", "moon.txt"):
        cases = [
            q for q in dataset
            if q.get("document") == document
            and q.get("language") == "EN"
            and q.get("category") == "factual"
        ]
        selected.extend(cases[:3])

    selected.extend([
        q for q in dataset
        if q.get("language") == "TA"
        and q.get("category") == "factual"
    ][:3])

    selected.extend([
        q for q in dataset
        if q.get("document") is None
        and q.get("category") == "unsupported"
    ][:3])

    if len(selected) != 15:
        raise RuntimeError(
            f"Expected 15 questions, found {len(selected)}. "
            f"Dataset categories: "
            f"{sorted({str(q.get('category')) for q in dataset})}"
        )

    assert len({q["id"] for q in selected}) == 15

    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    output = ROOT / "docs" / "chunk_comparison_runs" / stamp
    output.mkdir(parents=True, exist_ok=False)

    engines = {}
    results = []

    previous_runs = sorted(
        (ROOT / "docs" / "chunk_comparison_runs").glob(
            "*/results.json"
        ),
        reverse=True
    )

    selected_ids = {case["id"] for case in selected}

    if previous_runs:
        previous = json.loads(
            previous_runs[0].read_text(encoding="utf-8")
        )

        preserved = {}

        for row in previous:
            if (
                row.get("error") is None
                and row.get("id") in selected_ids
                and row.get("chunk_size") in (300, 800)
            ):
                key = (row["id"], row["chunk_size"])
                preserved[key] = row

        results = list(preserved.values())

    completed = {
        (row["id"], row["chunk_size"])
        for row in results
    }

    save(output / "results.json", results)

    print("Preserved evaluations:", len(results))
    print("Remaining evaluations:", 30 - len(results))


    print("\n=== INITIALIZING CONFIGURATIONS ===")

    for size in (300, 800):
        started = time.perf_counter()

        engines[size] = RAG(size)
        engines[size].retrieve(
            "Document initialization", "hybrid"
        )

        print(
            f"{size} characters: "
            f"{time.perf_counter()-started:.3f}s",
            flush=True
        )

    print("\n=== DIRECT ANSWER COMPARISON ===")
    print("Questions: 15")
    print("Configurations: 2")
    print("Total evaluations: 30")

    for index, case in enumerate(selected):

        sizes = (300, 800) if index % 2 == 0 else (800, 300)

        for size in sizes:

            if (case["id"], size) in completed:
                print(
                    f"SKIP: {case['id']} | {size} characters",
                    flush=True
                )
                continue

            time.sleep(3)
            started = time.perf_counter()

            row = {
                "id": case["id"],
                "question": case["question"],
                "language": case["language"],
                "category": case["category"],
                "expected_document": case.get("document"),
                "expected_evidence": case.get("evidence"),
                "chunk_size": size,
                "answer_correct": None,
                "error": None
            }

            try:
                answer, sources = engines[size].ask(
                    case["question"], "hybrid"
                )

                refused = answer == REFUSAL

                exact = bool(sources) and all(
                    bool(s.get("quote"))
                    and s["quote"] in s["text"]
                    for s in sources
                )

                source_match = any(
                    s.get("document") == case.get("document")
                    for s in sources
                )

                evidence = normalize(case.get("evidence") or "")

                evidence_found = bool(evidence) and any(
                    s.get("document") == case.get("document")
                    and evidence in normalize(s.get("text", ""))
                    for s in sources
                )

                if case.get("document") is None:
                    passed = refused and not sources
                else:
                    passed = not refused and exact and source_match

                row.update({
                    "answer": answer,
                    "sources": sources,
                    "refused": refused,
                    "citation_exact": exact,
                    "source_match": source_match,
                    "expected_evidence_found": evidence_found,
                    "structural_pass": passed
                })

            except Exception as exc:
                row.update({
                    "answer": "",
                    "sources": [],
                    "structural_pass": False,
                    "error": type(exc).__name__
                })

            row["seconds"] = round(
                time.perf_counter() - started, 4
            )

            results.append(row)
            save(output / "results.json", results)

            print(
                f"\n[{len(results)}/30] "
                f"{case['id']} | {size} characters"
            )
            print("Question:", row["question"])
            print("Answer:", row["answer"])
            print("Expected evidence:", row["expected_evidence"])
            print("Structural pass:", row["structural_pass"])
            print("Latency:", row["seconds"], "seconds")
            print("Error:", row["error"], flush=True)

            if row["error"]:
                raise RuntimeError(
                    "Evaluation stopped. Partial results saved."
                )

    summary = []

    for size in (300, 800):

        rows = [
            r for r in results
            if r["chunk_size"] == size
        ]

        factual = [
            r for r in rows
            if r["expected_document"] is not None
        ]

        negative = [
            r for r in rows
            if r["expected_document"] is None
        ]

        summary.append({
            "chunk_size": size,
            "questions": len(rows),
            "structural_passes": sum(
                r["structural_pass"] for r in rows
            ),
            "factual_cases": len(factual),
            "factual_structural_passes": sum(
                r["structural_pass"] for r in factual
            ),
            "exact_citation_passes": sum(
                r["citation_exact"] for r in factual
            ),
            "expected_evidence_passes": sum(
                r["expected_evidence_found"] for r in factual
            ),
            "correct_refusals": sum(
                r["structural_pass"] for r in negative
            ),
            "mean_response_seconds": round(
                statistics.mean(r["seconds"] for r in rows), 4
            ),
            "median_response_seconds": round(
                statistics.median(r["seconds"] for r in rows), 4
            ),
            "provider_errors": sum(
                r["error"] is not None for r in rows
            ),
            "semantic_correctness": "Requires manual review"
        })

    save(output / "summary.json", summary)

    print("\n=== FINAL COMPARISON SUMMARY ===")
    print(json.dumps(summary, indent=2))

    print("\nLIVE EVALUATIONS:", len(results))
    print("RESULTS DIRECTORY:", output)
    print("MANUAL ANSWER REVIEW: REQUIRED")
    print("CHUNK COMPARISON EXECUTION: COMPLETE")


if __name__ == "__main__":
    main()
