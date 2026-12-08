import pytest

from reliability import (
    AnswerCache,
    ProviderUnavailable,
    retry_call,
    is_transient,
)


class FakeError(Exception):
    def __init__(self, code):
        self.code = code


@pytest.mark.parametrize(
    "status",
    [408, 429, 500, 502, 503, 504],
)
def test_transient_status(status):
    assert is_transient(FakeError(status))


@pytest.mark.parametrize(
    "status",
    [400, 401, 403, 404],
)
def test_permanent_status(status):
    assert not is_transient(FakeError(status))


def test_retry_recovers():
    calls = []

    def operation():
        calls.append(1)

        if len(calls) < 3:
            raise FakeError(503)

        return "success"

    assert retry_call(
        operation, sleeper=lambda _: None
    ) == "success"

    assert len(calls) == 3


def test_retry_exhausted():
    def operation():
        raise FakeError(503)

    with pytest.raises(ProviderUnavailable):
        retry_call(operation, sleeper=lambda _: None)


def test_no_retry_for_permanent_error():
    calls = []

    def operation():
        calls.append(1)
        raise FakeError(401)

    with pytest.raises(FakeError):
        retry_call(operation, sleeper=lambda _: None)

    assert len(calls) == 1


def test_cache_hit():
    cache = AnswerCache()
    cache.put("question", ("answer", [{"quote": "text"}]))

    assert cache.get("question")[0] == "answer"


def test_cache_miss():
    assert AnswerCache().get("missing") is None


def test_cache_expiration():
    cache = AnswerCache(ttl=0)
    cache.put("question", "answer")

    assert cache.get("question") is None


def test_cache_capacity():
    cache = AnswerCache(capacity=2)

    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("c", 3)

    assert cache.get("a") is None
    assert cache.get("c") == 3


def test_cache_isolation():
    cache = AnswerCache()
    cache.put("question", {"answer": "original"})

    value = cache.get("question")
    value["answer"] = "modified"

    assert cache.get("question")["answer"] == "original"
