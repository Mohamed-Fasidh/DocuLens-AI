import time
import threading
import copy
from collections import OrderedDict


class ProviderUnavailable(RuntimeError):
    pass


def is_transient(exc):
    status = getattr(exc, "status_code", None)

    if status is None:
        status = getattr(exc, "code", None)

    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)

    try:
        status = int(status)
    except (TypeError, ValueError):
        status = None

    if status in (408, 429, 500, 502, 503, 504):
        return True

    return type(exc).__name__ in {
        "Timeout",
        "TimeoutError",
        "ConnectTimeout",
        "ReadTimeout",
        "ConnectionError",
        "ConnectError",
        "ReadError",
        "RemoteProtocolError",
    }


def retry_call(operation, attempts=3, sleeper=time.sleep):
    if attempts < 1:
        raise ValueError("Attempts must be positive")

    for attempt in range(attempts):
        try:
            started = time.perf_counter()
            result = operation()
            print(
                f"[LLM PROVIDER] attempt={attempt + 1} "
                f"elapsed={time.perf_counter() - started:.3f}s",
                flush=True,
            )
            return result

        except Exception as exc:
            if not is_transient(exc):
                raise

            if attempt == attempts - 1:
                raise ProviderUnavailable(
                    "Answer provider temporarily unavailable"
                ) from exc

            delay = min(2 ** attempt, 4)
            print(
                f"[LLM RETRY] attempt={attempt + 1} "
                f"error={type(exc).__name__} "
                f"delay={delay}s",
                flush=True,
            )
            sleeper(delay)


class AnswerCache:
    def __init__(self, capacity=128, ttl=900):
        self.capacity = capacity
        self.ttl = ttl
        self.entries = OrderedDict()
        self.lock = threading.Lock()

    def get(self, key):
        with self.lock:
            item = self.entries.get(key)

            if item is None:
                return None

            created, value = item

            if time.monotonic() - created >= self.ttl:
                del self.entries[key]
                return None

            self.entries.move_to_end(key)
            return copy.deepcopy(value)

    def put(self, key, value):
        with self.lock:
            self.entries[key] = (
                time.monotonic(),
                copy.deepcopy(value),
            )

            self.entries.move_to_end(key)

            while len(self.entries) > self.capacity:
                self.entries.popitem(last=False)
