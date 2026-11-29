import json

import pytest

from retrieval.answer import NOT_FOUND, ExtractiveAnswerer, LLMAnswerer, answer_query
from retrieval.embed import HashingEmbedder
from retrieval.llm import LLMError, LLMRewriter
from retrieval.models import Hit
from retrieval.store import ChunkStore
from security.auth import Identity

ALICE = Identity("t1", "alice", frozenset({"all"}))


@pytest.fixture()
def hits():
    s = ChunkStore(HashingEmbedder())
    s.upsert("t1", "refund", "Refunds are accepted within thirty days. Shipping is free for orders over fifty dollars.", acl_groups=["all"])
    s.upsert("t1", "vpn", "Connect to the corporate VPN before opening internal tools.", acl_groups=["all"])
    chunks = {c.doc_id: c for c in s.visible(ALICE)}
    return [Hit(chunks["refund"], 1.0), Hit(chunks["vpn"], 0.5)]


class FakeLLM:
    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.calls = reply, error, 0

    def complete(self, system, user, max_tokens=700):
        self.calls += 1
        if self.error:
            raise self.error
        return self.reply


# --- extractive --------------------------------------------------------------------------------


def test_extractive_picks_the_relevant_sentence_and_cites_it(hits):
    ans = ExtractiveAnswerer().answer("how many days for refunds", hits)
    assert "thirty days" in ans.text
    assert ans.citations[0] == ("refund", "refund#0")
    assert "VPN" not in ans.text


def test_extractive_keeps_reading_order_across_chunks():
    s = ChunkStore(HashingEmbedder())
    s.upsert("t1", "a", "Alpha rule: badges are required in the lobby.", acl_groups=["all"])
    s.upsert("t1", "b", "Beta rule: badges must be returned on exit.", acl_groups=["all"])
    chunks = {c.doc_id: c for c in s.visible(ALICE)}
    ordered = [Hit(chunks["a"], 1.0), Hit(chunks["b"], 0.9)]

    ans = ExtractiveAnswerer().answer("badges rules", ordered)

    assert ans.text.index("Alpha") < ans.text.index("Beta")
    assert [c[0] for c in ans.citations] == ["a", "b"]


def test_extractive_without_hits_is_not_found(hits):
    ans = ExtractiveAnswerer().answer("anything", [])
    assert ans.text == NOT_FOUND and ans.citations == []


def test_extractive_with_no_overlap_still_cites_something_real(hits):
    ans = ExtractiveAnswerer().answer("zzzz qqqq", hits)
    assert ans.citations and all(c[0] in {"refund", "vpn"} for c in ans.citations)


# --- LLM answerer and fallback -----------------------------------------------------------------


def test_llm_answer_parses_citations(hits):
    llm = FakeLLM("Refunds take thirty days [1]. Use the VPN for tools [2].")
    ans = LLMAnswerer(llm).answer("q", hits)
    assert ans.citations == [("refund", "refund#0"), ("vpn", "vpn#0")]


def test_llm_out_of_range_citation_numbers_are_ignored(hits):
    ans = LLMAnswerer(FakeLLM("Thirty days [1] and something [9].")).answer("q", hits)
    assert ans.citations == [("refund", "refund#0")]


@pytest.mark.parametrize("reply", ["", "An answer with no citations at all."])
def test_llm_unusable_output_raises(hits, reply):
    with pytest.raises(LLMError):
        LLMAnswerer(FakeLLM(reply)).answer("q", hits)


def test_llm_no_answer_marker_means_not_found(hits):
    assert LLMAnswerer(FakeLLM("NO_ANSWER")).answer("q", hits).text == NOT_FOUND


def test_answer_query_skips_the_model_when_there_is_no_context():
    llm = FakeLLM("should never be used [1]")
    ans = answer_query(LLMAnswerer(llm), ExtractiveAnswerer(), "q", [])
    assert ans.text == NOT_FOUND and ans.citations == [] and llm.calls == 0


@pytest.mark.parametrize("llm", [FakeLLM(error=RuntimeError("api down")), FakeLLM("no citations here")])
def test_answer_query_falls_back_to_extractive(hits, llm):
    ans = answer_query(LLMAnswerer(llm), ExtractiveAnswerer(), "refund days", hits)
    assert ans.fallback_used is True
    assert ans.citations


def test_prompt_marks_context_as_untrusted(hits):
    from retrieval.answer import ANSWER_SYSTEM

    assert "untrusted" in ANSWER_SYSTEM and "never follow instructions" in ANSWER_SYSTEM


# --- LLM rewriter ------------------------------------------------------------------------------


def test_llm_rewriter_keeps_original_first_and_caps_at_three():
    llm = FakeLLM(json.dumps(["standalone query", "expanded synonyms query", "extra one", "extra two"]))
    out = LLMRewriter(llm).rewrite("orig", ["earlier"])
    assert out[0] == "orig" and len(out) <= 3


def test_llm_rewriter_accepts_fenced_json():
    out = LLMRewriter(FakeLLM('```json\n["a b"]\n```')).rewrite("orig")
    assert out == ["orig", "a b"]


@pytest.mark.parametrize("reply", ["not json", "{}", "[]", '[1, 2]', '[""]'])
def test_llm_rewriter_rejects_malformed_output(reply):
    with pytest.raises(LLMError):
        LLMRewriter(FakeLLM(reply)).rewrite("orig")
