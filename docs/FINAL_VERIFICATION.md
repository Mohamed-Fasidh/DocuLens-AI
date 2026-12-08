# Final Verification

## Observed results

- Regression tests: 54/54 passed.
- Dependency conflicts: zero.
- Document integrity: 3/3 passed.
- Development Recall@3: 50/50.
- Paraphrase retrieval: 11/12.
- Mean retrieval latency: 7.62 ms.
- Latest observed engine initialization: 3.98 seconds.
- Four reviewed final-version live responses: correct.
- Mean latency across these responses: 3.41 seconds.

## Outstanding verification

- Full final-version automated live acceptance.
- Independent held-out evaluation.
- Docker build and runtime verification.
- Remote GitHub Actions execution.
- Multi-user privacy and load testing.
- Public source redistribution review.

No unverified results are represented as passed.

## Post-Optimization Verification

Verified on December 8, 2026.

| Metric | Verified result |
|---|---|
| Regression tests | 54/54 passed |
| Dependency conflicts | 0 |
| Document integrity | 3/3 passed |
| Retrieval evaluations | 200 |
| Selected chunk size | 800 characters |
| Retrieval strategy | Hybrid |
| Development Recall@3 | 100% (50/50) |
| English Recall@3 | 100% (40/40) |
| Tamil Recall@3 | 100% (10/10) |
| Mean retrieval latency | 8.61 ms |
| P95 retrieval latency | 14.02 ms |
| MRR | 0.8833 |
| Engine initialization | 1.574 s |
| Live structural acceptance | 29/29 |
| English factual cases | 9/9 |
| Tamil factual cases | 10/10 |
| Unsupported question refusals | 6/6 |
| Prompt injection test passes | 4/4 |
| Provider errors | 0 |
| Mean live response latency | 5.456 s |
| Cached response latency | 0.870 ms |

### Performance Engineering

- Quantized ONNX INT8 multilingual embeddings.
- Persistent vector index caching.
- FAISS and BM25 hybrid retrieval.
- Reusable LLM client.
- Provider timing and retry diagnostics.
- Validated answer caching.
- Exact source quotation validation.

A four-question comparison measured a reduction in
mean response latency from 12.886 s to 6.550 s.
Warm response latency decreased from 12.025 s
to 3.366 s in that comparison.

These are observed measurements, not guaranteed
production latency or isolated causal effects.

### Evaluation Limitations

- Retrieval results use a development dataset.
- Structural acceptance does not establish semantic
  correctness or complete factual entailment.
- Full independent citation review remains pending.
- Provider latency varies between requests.
- Independent held-out evaluation and production
  load testing remain pending.
- Four prompt injection cases do not establish
  comprehensive security resistance.

### Verification Evidence

- docs/evaluation_summary.json
- docs/evaluation.json
- docs/final_acceptance_summary.json
- docs/final_acceptance_results.json

## Direct Chunk-Size Answer Comparison

The same 15 development questions were evaluated using
300-character and 800-character chunks with hybrid retrieval,
the same embedding model and LLM, and a top-three evidence limit.

The dataset included nine English factual questions,
three Tamil factual questions and three unsupported questions.

| Metric | 300 characters | 800 characters |
|---|---:|---:|
| Factual answer correctness | 12/12 | 12/12 |
| Source-grounded answers | 12/12 | 12/12 |
| Exact citation validation | 12/12 | 12/12 |
| Structural validation | 15/15 | 15/15 |
| Literal expected evidence coverage | 91.67% | 100% |
| Correct unsupported refusals | 3/3 | 3/3 |
| Mean response latency | 5.3968 s | 1.4913 s |
| Median response latency | 1.6318 s | 1.1049 s |
| Development Recall@3 | 98% | 100% |

**Conclusion:** Both configurations tied on factual correctness.
The 800-character hybrid configuration remains the default
because of higher development retrieval recall, complete literal
evidence coverage and lower observed response latency.

**Evidence mismatch:** The 300-character configuration correctly
answered Q015 using evidence containing "oxidization" rather
than the expected literal keyword "oxidize". This was a
keyword-matching limitation, not an incorrect answer.

**Limitations:** The questions came from the development dataset.
Semantic review was AI-assisted, not independently human-verified.
The initial run experienced a provider interruption and was resumed.
Provider variability and retries may influence measured latency.
The observed 72.37% mean latency reduction cannot be attributed
solely to chunk size.

**Reproduction:** From the project root, run
`python -m scripts.compare_chunk_answers` with the configured
environment and dependencies.

Evidence:
- [Comparison results](chunk_comparison_results.json)
- [Comparison summary](chunk_comparison_summary.json)
