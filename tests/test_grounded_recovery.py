import json
import pytest

from rag import (
    REFUSAL,
    validate_detailed,
    grounded_generate,
)

ROWS = [
    {
        "document": "sample.txt",
        "text": "The sample document contains verified evidence.",
    }
]

VALID = json.dumps({
    "answer": "Verified evidence.",
    "evidence": [{
        "source": 1,
        "quote": "verified evidence",
    }],
})

REFUSED = json.dumps({
    "answer": REFUSAL,
    "evidence": [],
})


@pytest.mark.parametrize("raw,status", [
    ("bad", "invalid_json"),
    ("null", "invalid_schema"),
    ("{}", "invalid_answer"),
    ('{"answer":"Example"}', "missing_evidence"),
    (REFUSED, "unsupported"),
    (VALID, "valid"),
])
def test_validation_categories(raw, status):
    assert validate_detailed(raw, ROWS)[1] == status


def test_invalid_source():
    raw = json.dumps({
        "answer": "Example",
        "evidence": [{"source": 2, "quote": "verified"}],
    })
    assert validate_detailed(raw, ROWS)[1] == "invalid_source"


def test_fabricated_quote():
    raw = json.dumps({
        "answer": "Example",
        "evidence": [{"source": 1, "quote": "invented"}],
    })
    result, status = validate_detailed(raw, ROWS)
    assert status == "quote_mismatch"
    assert result == (REFUSAL, [])


def test_successful_correction():
    responses = iter(["invalid json", VALID])
    calls = []

    def generate(prompt):
        calls.append(prompt)
        return next(responses)

    answer, sources = grounded_generate(
        generate, "Original prompt", ROWS
    )

    assert answer == "Verified evidence."
    assert sources
    assert len(calls) == 2
    assert "invalid_json" in calls[1]


def test_failed_correction_refuses():
    calls = []

    def generate(prompt):
        calls.append(prompt)
        return "invalid json"

    assert grounded_generate(
        generate, "Prompt", ROWS
    ) == (REFUSAL, [])

    assert len(calls) == 2


@pytest.mark.parametrize("response", [VALID, REFUSED])
def test_no_unnecessary_correction(response):
    calls = []

    def generate(prompt):
        calls.append(prompt)
        return response

    grounded_generate(generate, "Prompt", ROWS)

    assert len(calls) == 1


def test_provider_failure_propagates():
    def generate(prompt):
        raise RuntimeError("Provider failed")

    with pytest.raises(RuntimeError):
        grounded_generate(generate, "Prompt", ROWS)
