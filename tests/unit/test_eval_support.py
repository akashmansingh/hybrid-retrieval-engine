import pytest

from eval.datasets import make_smoke_dataset
from eval.rewrite_cache import CachedRewriter
from eval.tenancy import build_tenant_world
from security.auth import Identity

# --- tenant world ------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def world_and_data():
    ds = make_smoke_dataset(seed=5, n_docs=120, n_queries=30)
    return build_tenant_world(ds, n_tenants=3, n_groups=4, seed=9), ds


def test_world_is_deterministic():
    ds = make_smoke_dataset(seed=5, n_docs=60, n_queries=10)
    a, b = build_tenant_world(ds, seed=1), build_tenant_world(ds, seed=1)
    assert a.tenant_of_doc == b.tenant_of_doc and a.query_identity == b.query_identity
    assert build_tenant_world(ds, seed=2).tenant_of_doc != a.tenant_of_doc


def test_every_doc_has_one_tenant_and_a_non_empty_group_set(world_and_data):
    w, ds = world_and_data
    assert set(w.tenant_of_doc) == set(ds.docs)
    assert all(g for g in w.groups_of_doc.values())
    assert len(set(w.tenant_of_doc.values())) == 3


def test_every_query_can_read_at_least_its_anchor_doc(world_and_data):
    w, ds = world_and_data
    for qid in ds.queries:
        assert w.qrels[qid], f"{qid} has no readable relevant document"
        for doc in w.qrels[qid]:
            assert w.permitted(w.query_identity[qid], doc)
        assert set(w.qrels[qid]) <= set(ds.qrels[qid])


def test_intruders_belong_to_another_tenant_and_can_read_nothing_of_the_victims(world_and_data):
    w, ds = world_and_data
    for qid in ds.queries:
        victim, intruder = w.query_identity[qid], w.intruder_identity[qid]
        assert intruder.tenant_id != victim.tenant_id
        owned = [d for d, t in w.tenant_of_doc.items() if t == victim.tenant_id]
        assert owned and not any(w.permitted(intruder, d) for d in owned)


def test_outsiders_share_the_askers_tenant_but_hold_no_group_and_can_read_nothing(world_and_data):
    w, ds = world_and_data
    for qid in ds.queries:
        asker, outsider = w.query_identity[qid], w.outsider_identity[qid]
        assert outsider.tenant_id == asker.tenant_id and outsider.user_id != asker.user_id
        assert outsider.groups == frozenset()
        assert not any(w.permitted(outsider, d) for d in ds.docs)


def test_permitted_rule():
    ds = make_smoke_dataset(seed=1, n_docs=20, n_queries=5)
    w = build_tenant_world(ds, seed=0)
    doc = sorted(ds.docs)[0]
    tenant, groups = w.tenant_of_doc[doc], w.groups_of_doc[doc]
    assert w.permitted(Identity(tenant, "u", frozenset(groups)), doc)
    assert not w.permitted(Identity(tenant, "u", frozenset({"other-group"})), doc)
    assert not w.permitted(Identity("tenant-x", "u", frozenset(groups)), doc)
    assert not w.permitted(Identity(tenant, "u", frozenset(groups)), "unknown-doc")


def test_world_needs_two_tenants():
    with pytest.raises(ValueError):
        build_tenant_world(make_smoke_dataset(n_docs=10, n_queries=2), n_tenants=1)


# --- rewrite cache -----------------------------------------------------------------------------


class Counting:
    def __init__(self):
        self.calls = 0

    def rewrite(self, query, history=()):
        self.calls += 1
        return [query, f"{query} extra"]


def test_second_identical_rewrite_is_served_from_cache():
    inner = Counting()
    rw = CachedRewriter(inner)
    assert rw.rewrite("q") == rw.rewrite("q") == ["q", "q extra"]
    assert inner.calls == 1 and rw.calls == 1


def test_history_is_part_of_the_key():
    inner = Counting()
    rw = CachedRewriter(inner)
    rw.rewrite("q", ["earlier"])
    rw.rewrite("q", [])
    assert inner.calls == 2


def test_cache_persists_across_instances(tmp_path):
    path = tmp_path / "sub" / "rewrites.json"
    first = Counting()
    CachedRewriter(first, path).rewrite("q")
    second = Counting()
    assert CachedRewriter(second, path).rewrite("q") == ["q", "q extra"]
    assert second.calls == 0 and first.calls == 1


def test_errors_are_not_cached():
    class Flaky:
        def __init__(self):
            self.n = 0

        def rewrite(self, query, history=()):
            self.n += 1
            if self.n == 1:
                raise RuntimeError("api down")
            return [query]

    inner = Flaky()
    rw = CachedRewriter(inner)
    with pytest.raises(RuntimeError):
        rw.rewrite("q")
    assert rw.rewrite("q") == ["q"] and inner.n == 2


def test_returned_lists_are_copies():
    rw = CachedRewriter(Counting())
    rw.rewrite("q").append("tampered")
    assert rw.rewrite("q") == ["q", "q extra"]


def test_rewrite_cache_keys_include_rewriter_identity_and_handle_corrupt_file(tmp_path):
    class RulesLike:
        def __init__(self):
            self.calls = 0

        def rewrite(self, query, history=()):
            self.calls += 1
            return [query, "rules-variant"]

    class LLMLike:
        def __init__(self, model: str):
            self.calls = 0
            self._client = type("C", (), {"_model": model})()

        def rewrite(self, query, history=()):
            self.calls += 1
            return [query, f"llm-{self._client._model}"]

    path = tmp_path / "rw.json"
    rules = RulesLike()
    llm_a = LLMLike("model-a")
    llm_b = LLMLike("model-b")
    assert CachedRewriter(rules, path).rewrite("q") == ["q", "rules-variant"]
    # Switching rewriter class or model MUST miss the cached rule-based entry.
    assert CachedRewriter(llm_a, path).rewrite("q") == ["q", "llm-model-a"]
    assert llm_a.calls == 1
    assert CachedRewriter(llm_b, path).rewrite("q") == ["q", "llm-model-b"]
    assert llm_b.calls == 1

    # Corrupt/empty cache file must not crash construction.
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not-json", encoding="utf-8")
    assert CachedRewriter(rules, corrupt).rewrite("q") == ["q", "rules-variant"]
    empty = tmp_path / "empty.json"
    empty.write_text("", encoding="utf-8")
    assert CachedRewriter(rules, empty).rewrite("q") == ["q", "rules-variant"]
