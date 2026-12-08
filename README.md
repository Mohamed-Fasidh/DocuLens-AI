# DocuLens AI

Evidence-first multilingual document question answering
for the VisionNex AI Internship assignment.

## Overview

DocuLens AI answers English and Tamil questions using
three NASA planetary science documents.

The application retrieves the three most relevant chunks
and generates answers with exact supporting quotations.

Unsupported questions receive:
"I don't know from these documents".

## Architecture

Question -> Query expansion -> ONNX embeddings ->
FAISS and BM25 -> Reciprocal rank fusion ->
Top 3 chunks -> LLM -> Citation validation ->
Answer or refusal.

## Technology choices

| Component | Technology | Reason |
|---|---|---|
| Language | Python 3.11 | Mature AI ecosystem |
| Interface | Streamlit | Interactive workspace |
| Embeddings | Multilingual E5-small | Multilingual retrieval |
| Runtime | ONNX INT8 | Efficient CPU inference |
| Vector store | FAISS | Local exact similarity search |
| Lexical search | BM25 | Complements semantic search |
| Ranking | Reciprocal rank fusion | Combines retrieval signals |
| Generation | Gemini or Ollama | Configurable hosted or local generation |
| Testing | pytest | Repeatable offline tests |

## Installation

Install Python 3.11 and execute these commands
from the project directory.

    python -m venv .venv
    .venv/Scripts/python.exe -m pip install -r requirements-dev.txt

Copy .env.example to .env and configure an available,
authorized answer provider.

For local inference, Ollama requires a running server
and an installed model.

Never commit .env or provider credentials.

Start the application:

    .venv/Scripts/python.exe -m streamlit run app.py

Open http://localhost:8501.

The first run downloads the embedding model.
Subsequent runs reuse the model and vector index.

ONNX is the default embedding backend.
The optional Torch backend uses requirements-torch.txt.

## Configuration details

On Windows PowerShell, create the local configuration:

    Copy-Item .env.example .env

Use a provider you are authorized to access.
For local inference, configure the Ollama provider
and ensure the selected model is available.

The tested hosted model was gemini-3.5-flash-lite.
It was selected after successful provider availability
and response latency comparisons.

Provider credentials must remain outside version control.

The first embedding model download requires internet access.
Cached model files can be reused during later runs.

## Source documents

| Document | Publisher | Source |
|---|---|---|
| earth.txt | NASA Science | https://science.nasa.gov/earth/facts/ |
| mars.txt | NASA Science | https://science.nasa.gov/mars/facts/ |
| moon.txt | NASA Science | https://science.nasa.gov/moon/facts/ |

These documents were selected because they provide a small, consistent scientific corpus with clear facts suitable for multilingual retrieval, citation verification and unsupported-question testing.

Source metadata and SHA-256 checksums are recorded
in docs/sources.json.

Review source reuse terms and third-party notices
before publicly redistributing the corpus.

## Development evaluation (initial benchmark)

The dataset contains 60 cases: 40 English factual,
10 Tamil factual and 10 negative questions.

The retrieval benchmark evaluates 50 factual cases
under four configurations.

| Chunk size | Strategy | Top-1 | Recall@3 | Mean latency |
|---|---|---:|---:|---:|
| 300 | dense | 80% | 96% | 8.07 ms |
| 300 | hybrid | 78% | 98% | 8.81 ms |
| 800 | dense | 74% | 94% | 7.53 ms |
| 800 | hybrid | 78% | 100% | 7.62 ms |

### Initial selected configuration

- Chunk size: 800 characters
- Strategy: hybrid
- Recall@3: 100%
- Top-1 retrieval: 78%
- MRR: 0.8833
- Mean retrieval latency: 7.62 ms
- P95 retrieval latency: 14.14 ms
- English Recall@3: 100%
- Tamil Recall@3: 100%

Paraphrase retrieval passed 11 of 12 development cases.

These development results do not establish independent
generalization or generated-answer accuracy.

## Actual answer evaluation

The following are actual generated answers from the
final 800-character hybrid comparison report.

| Question | Actual generated answer | Review result |
|---|---|---|
| What is the origin of Earth's name? | The name Earth originates from a Germanic word that simply means "the ground." | Correct |
| Why does Mars appear red? | Mars appears red because iron minerals in the Martian dirt oxidize, or rust, causing the surface to look red. Additionally, dust gets kicked up into the atmosphere, which from a distance also makes the planet appear mostly red. | Correct |
| What is the radius of Mars in kilometers? | The radius of Mars is 3,390 kilometers (2,106 miles). | Correct |
| பூமியின் வளிமண்டலத்தில் நைட்ரஜன் எத்தனை சதவீதம் உள்ளது? | பூமியின் வளிமண்டலத்தில் 78% நைட்ரஜன் உள்ளது. | Correct |
| What is the capital of France? | I don't know from these documents | Correct refusal |

Answers were reviewed against saved source evidence
with AI assistance. Independent human review is pending.

Full evidence:
[Comparison results](docs/chunk_comparison_results.json).

## Historical response latency (earlier run)

| Question | Latency |
|---|---:|
| Mars moons in Tamil | 6.86 s |
| Earth name origin | 1.73 s |
| Mars red color | 2.88 s |
| France refusal | 2.16 s |

Mean across these four responses: 3.41 seconds.

## Reliability features

- Exact quotation validation.
- One correction attempt for structurally invalid responses.
- Transient provider retries.
- Session-scoped answer caching.
- Persistent failed-question retry.
- Source document integrity checks.
- Conversation export.

## Testing

    .venv/Scripts/python.exe -m pytest -q
    .venv/Scripts/python.exe scripts/verify_sources.py
    .venv/Scripts/python.exe evaluate.py

Live acceptance testing requires a configured provider
and is separate from offline regression testing.

## Limitations and improvements

Exact quotation validation verifies source text integrity,
not semantic entailment.

Tamil expansion uses a domain-specific glossary.
The small development corpus limits generalization.

Future improvements include independent evaluation,
semantic answer grading, broader multilingual retrieval,
and multi-user load testing.

Provider outages can increase response latency.

## Verification status

- 54 offline regression tests passed.
- Three source document checksums passed.
- Local Streamlit startup verified.
- Four final-version live responses reviewed.
- Remote GitHub Actions passed for commit `255f546`.
- Docker runtime verification remains pending.

This is an internship assignment release candidate,
not a certified production service.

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
- [Comparison results](docs/chunk_comparison_results.json)
- [Comparison summary](docs/chunk_comparison_summary.json)

## Final submission summary

| Verification | Final recorded result |
|---|---|
| Offline regression tests | 54/54 |
| Source document integrity | 3/3 |
| Development retrieval Recall@3 | 50/50 |
| Final live structural acceptance | 29/29 |
| Direct chunk comparison | 30/30 |
| Reviewed factual comparison answers | 24/24 |
| Correct comparison refusals | 6/6 |
| Selected chunk size | 800 characters |
| Selected retrieval mode | Hybrid |

These results describe the recorded development
and acceptance evaluations, not universal accuracy.

## Continuous integration

[![DocuLens CI](https://github.com/Mohamed-Fasidh/DocuLens-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/Mohamed-Fasidh/DocuLens-AI/actions)

The workflow checks dependencies, Python compilation,
regression tests and document integrity.

## Demonstration

The demonstration covers English and Tamil questions,
exact source citations, unsupported-question refusal,
and the chunk-size evaluation.

The video link is supplied with the assignment submission.

## Assignment scope

This repository implements the required Mini Document
Q&A Assistant and both bonus tasks.

It is an evaluated internship assignment, not a
certified production service.
