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
