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


def test_oldest_session_is_evicted_when_over_capacity():
    m = ConversationMemory(max_sessions=2)
    m.add("t", "u", "s1", "a")
    m.add("t", "u", "s2", "b")
    m.add("t", "u", "s3", "c")
    assert m.recent_queries("t", "u", "s1") == []
    assert m.recent_queries("t", "u", "s3") == ["c"]
