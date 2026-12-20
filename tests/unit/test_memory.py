from core.memory import ConversationMemory


def test_remembers_queries_in_order():
    m = ConversationMemory()
    m.add("t1", "alice", "s1", "first")
    m.add("t1", "alice", "s1", "second")
    assert m.recent_queries("t1", "alice", "s1") == ["first", "second"]


def test_memory_never_crosses_tenant_user_or_session():
    m = ConversationMemory()
    m.add("t1", "alice", "s1", "secret question")
    assert m.recent_queries("t2", "alice", "s1") == []
    assert m.recent_queries("t1", "bob", "s1") == []
    assert m.recent_queries("t1", "alice", "s2") == []
    assert m.summary("t2", "alice", "s1") == ""


def test_old_turns_fold_into_a_bounded_summary():
    m = ConversationMemory(max_turns=2, summary_chars=20)
    for q in ["one", "two", "three", "four", "five"]:
        m.add("t", "u", "s", q)
    assert m.recent_queries("t", "u", "s") == ["four", "five"]
    summary = m.summary("t", "u", "s")
    assert "one" in summary or "two" in summary or "three" in summary
    assert len(summary) <= 20


def test_returned_list_is_a_copy():
    m = ConversationMemory()
    m.add("t", "u", "s", "q")
    m.recent_queries("t", "u", "s").append("tampered")
    assert m.recent_queries("t", "u", "s") == ["q"]


def test_oldest_session_of_a_tenant_is_evicted_when_that_tenant_is_over_its_cap():
    m = ConversationMemory(max_sessions_per_tenant=2)
    m.add("t", "u", "s1", "a")
    m.add("t", "u", "s2", "b")
    m.add("t", "u", "s3", "c")
    assert m.recent_queries("t", "u", "s1") == []
    assert m.recent_queries("t", "u", "s3") == ["c"]


def test_a_noisy_tenant_cannot_evict_another_tenants_history():
    m = ConversationMemory(max_sessions_per_tenant=5)
    m.add("victim", "alice", "s1", "my earlier question")
    for i in range(500):
        m.add("attacker", "mallory", f"s{i}", "spam")
    assert m.recent_queries("victim", "alice", "s1") == ["my earlier question"]
    assert len([i for i in range(500) if m.recent_queries("attacker", "mallory", f"s{i}")]) == 5


def test_touching_a_session_keeps_it_from_being_evicted():
    m = ConversationMemory(max_sessions_per_tenant=2)
    m.add("t", "u", "keep", "1")
    m.add("t", "u", "other", "2")
    m.add("t", "u", "keep", "3")  # keep is now most recent
    m.add("t", "u", "new", "4")
    assert m.recent_queries("t", "u", "keep") == ["1", "3"]
    assert m.recent_queries("t", "u", "other") == []


def test_total_number_of_tenants_is_bounded_too():
    m = ConversationMemory(max_tenants=3)
    for i in range(5):
        m.add(f"t{i}", "u", "s", "q")
    assert m.recent_queries("t0", "u", "s") == [] and m.recent_queries("t4", "u", "s") == ["q"]


def test_memory_retention_ttl_expires_old_sessions():
    now = [1000.0]
    m = ConversationMemory(retention_s=60.0, clock=lambda: now[0])
    m.add("t1", "alice", "s1", "old question")
    now[0] = 1070.0
    m.purge_expired()
    assert m.recent_queries("t1", "alice", "s1") == []


def test_memory_persists_to_sqlite_and_retrieves_only_owner_scope(tmp_path):
    from security.auth import Identity

    db = tmp_path / "memory.db"
    m1 = ConversationMemory(db_path=db)
    m1.add("t1", "alice", "s1", "qdrant payload pre-filtering rules")
    m1.add("t1", "alice", "s2", "unrelated lunch order")
    m1.add("t1", "bob", "s1", "qdrant payload secret for bob")
    m1.add("t2", "alice", "s1", "qdrant payload in tenant two")

    # Reload from disk into a fresh instance
    m2 = ConversationMemory(db_path=db)
    assert m2.recent_queries("t1", "alice", "s1") == ["qdrant payload pre-filtering rules"]

    alice = Identity("t1", "alice", frozenset({"eng"}))
    hits = m2.search_memory(alice, "qdrant payload", k=5)
    assert len(hits) == 1
    assert hits[0].session_id == "s1"
    assert hits[0].text == "qdrant payload pre-filtering rules"


def test_memory_purges_expired_rows_on_load(tmp_path):
    now = [1000.0]
    db = tmp_path / "mem_ttl.db"
    m1 = ConversationMemory(retention_s=30.0, db_path=db, clock=lambda: now[0])
    m1.add("t1", "alice", "s1", "ephemeral question")

    now[0] = 1100.0
    m2 = ConversationMemory(retention_s=30.0, db_path=db, clock=lambda: now[0])
    assert m2.recent_queries("t1", "alice", "s1") == []


def test_memory_summary_chars_zero_clear_memory_and_platform_adapter(tmp_path):
    from core.memory import PlatformMemoryAdapter

    db = tmp_path / "m.db"
    m = ConversationMemory(max_turns=1, summary_chars=0, max_sessions_per_tenant=2, db_path=db)
    m.add("t1", "alice", "s1", "first")
    m.add("t1", "alice", "s1", "second")
    assert m.summary("t1", "alice", "s1") == ""

    # LRU RAM eviction must NOT delete persisted SQLite rows.
    m.add("t1", "alice", "s2", "q2")
    m.add("t1", "alice", "s3", "q3")
    assert m.recent_queries("t1", "alice", "s1") == []
    m_reloaded = ConversationMemory(db_path=db)
    assert m_reloaded.recent_queries("t1", "alice", "s1") == ["second"]

    # PlatformMemoryAdapter satisfies platform_router Protocol and isolates tenant/user.
    adapter = PlatformMemoryAdapter(m_reloaded)
    m_reloaded.add("t1", "bob", "s1", "second secret bob")
    hits = adapter.search_memory(tenant_id="t1", user_id="alice", query="second", k=5)
    assert len(hits) == 1 and hits[0]["text"] == "second"
    assert adapter.clear_memory(tenant_id="t1", user_id="alice") >= 1
    assert adapter.search_memory(tenant_id="t1", user_id="alice", query="second", k=5) == []
    assert len(adapter.search_memory(tenant_id="t1", user_id="bob", query="second", k=5)) == 1
    m.close()
    m_reloaded.close()


def test_memory_max_turns_zero_does_not_fold_into_summary():
    m = ConversationMemory(max_turns=0, summary_chars=100)
    m.add("t1", "alice", "s1", "ephemeral secret question")
    assert m.recent_queries("t1", "alice", "s1") == []
    assert m.summary("t1", "alice", "s1") == ""

