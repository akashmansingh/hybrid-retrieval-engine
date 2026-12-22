import pytest

from core.cache import TTLCache


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_get_put_and_miss_counters():
    c = TTLCache(max_size=4, ttl_s=10)
    assert c.get("a") is None
    c.put("a", 1)
    assert c.get("a") == 1
    assert (c.hits, c.misses) == (1, 1)


def test_entries_expire_after_ttl():
    clock = Clock()
    c = TTLCache(max_size=4, ttl_s=10, clock=clock)
    c.put("a", 1)
    clock.now = 10
    assert c.get("a") == 1
    clock.now = 10.5
    assert c.get("a") is None
    assert len(c) == 0


def test_least_recently_used_is_evicted():
    c = TTLCache(max_size=2, ttl_s=10)
    c.put("a", 1)
    c.put("b", 2)
    c.get("a")  # a is now most recent
    c.put("c", 3)
    assert c.get("b") is None
    assert c.get("a") == 1 and c.get("c") == 3


def test_overwrite_refreshes_value_and_clear_empties():
    c = TTLCache(max_size=2, ttl_s=10)
    c.put("a", 1)
    c.put("a", 2)
    assert c.get("a") == 2 and len(c) == 1
    c.clear()
    assert len(c) == 0


def test_cached_none_is_distinguishable_with_default():
    c = TTLCache()
    c.put("k", None)
    sentinel = object()
    assert c.get("k", sentinel) is None
    assert c.get("missing", sentinel) is sentinel


@pytest.mark.parametrize("size,ttl", [(0, 1), (1, 0), (1, -1), (1, float("nan")), (1, float("inf"))])
def test_invalid_config(size, ttl):
    with pytest.raises(ValueError):
        TTLCache(max_size=size, ttl_s=ttl)
