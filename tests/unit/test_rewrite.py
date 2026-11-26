import pytest

from retrieval.rewrite import RuleBasedRewriter, detect_intent

RW = RuleBasedRewriter()


def test_original_query_is_always_first():
    assert RW.rewrite("How do I reset my password?")[0] == "How do I reset my password?"


def test_keyword_variant_drops_stopwords():
    assert "reset password" in RW.rewrite("How do I reset my password?")


def test_follow_up_picks_up_context_from_history():
    out = RW.rewrite("what about the deadline?", history=["How do I file an expense report?"])
    assert any("expense" in q and "report" in q and "deadline" in q for q in out)


def test_pronoun_follow_up_uses_history():
    out = RW.rewrite("when is it due", history=["tax filing"])
    assert any("tax" in q and "filing" in q for q in out)


def test_no_history_means_no_contextual_variant():
    out = RW.rewrite("what about the deadline?")
    assert all("expense" not in q for q in out)


def test_self_contained_long_query_ignores_history():
    q = "Explain the quarterly cloud server maintenance schedule in detail"
    out = RW.rewrite(q, history=["unrelated earlier question about cafeteria"])
    assert all("cafeteria" not in v for v in out)


def test_at_most_three_unique_variants():
    out = RW.rewrite("what about it", history=["alpha beta gamma delta"])
    assert 1 <= len(out) <= 3
    assert len(out) == len(set(out))


@pytest.mark.parametrize(
    "query,intent",
    [
        ("ERR404 on checkout", "keyword"),
        ("pneumonoultramicroscopic", "keyword"),
        ("How do refunds work?", "question"),
        ("refund policy", "statement"),
    ],
)
def test_detect_intent(query, intent):
    assert detect_intent(query) == intent
