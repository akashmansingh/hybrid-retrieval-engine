import time

import pytest

from core.reliability import StageTimeout, Trace, call_with_timeout, retry


def test_timeout_returns_value_when_fast():
    assert call_with_timeout(lambda: 42, timeout_s=2) == 42


def test_timeout_raises_when_slow():
    with pytest.raises(StageTimeout):
        call_with_timeout(lambda: time.sleep(1.0), timeout_s=0.05)


def test_timeout_propagates_the_original_error():
    def boom():
        raise KeyError("x")

    with pytest.raises(KeyError):
        call_with_timeout(boom, timeout_s=2)


def test_retry_succeeds_after_transient_failures_with_backoff():
    calls, sleeps = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("down")
        return "ok"

    assert retry(flaky, attempts=3, base_delay_s=0.1, sleep=sleeps.append) == "ok"
    assert len(calls) == 3
    assert sleeps == [0.1, 0.2]


def test_retry_reraises_last_error_after_attempts_exhausted():
    sleeps = []

    def always():
        raise ConnectionError("still down")

    with pytest.raises(ConnectionError):
        retry(always, attempts=3, base_delay_s=0.1, sleep=sleeps.append)
    assert len(sleeps) == 2, "no sleep after the final attempt"


def test_retry_only_catches_listed_errors():
    calls = []

    def wrong():
        calls.append(1)
        raise ValueError("not retryable")

    with pytest.raises(ValueError):
        retry(wrong, attempts=3, retry_on=(ConnectionError,), sleep=lambda s: None)
    assert len(calls) == 1


def test_trace_records_stages_and_flags_degradation():
    t = Trace()
    started = time.perf_counter()
    t.add("dense", 5, started)
    assert not t.degraded
    t.add("rerank", 5, started, status="degraded")
    t.note("reranker timed out; kept fused order")
    d = t.to_dict()
    assert [s["name"] for s in d["stages"]] == ["dense", "rerank"]
    assert d["degraded"] is True
    assert d["notes"] == ["reranker timed out; kept fused order"]
    assert all(isinstance(s["ms"], float) for s in d["stages"])
