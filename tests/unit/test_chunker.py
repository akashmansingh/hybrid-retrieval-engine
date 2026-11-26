import pytest

from ingest.chunker import chunk_text

def test_short_text_is_one_chunk():
    assert chunk_text("one two three", max_words=10, overlap=2) == ["one two three"]


def test_blank_text_has_no_chunks():
    assert chunk_text("  \n\t ") == []


def test_chunks_overlap_and_cover_everything():
    words = [f"w{i}" for i in range(50)]
    chunks = chunk_text(" ".join(words), max_words=20, overlap=5)
    assert all(len(c.split()) <= 20 for c in chunks)
    for a, b in zip(chunks, chunks[1:]):
        assert a.split()[-5:] == b.split()[:5]
    covered = {w for c in chunks for w in c.split()}
    assert covered == set(words)


def test_exact_fit_has_no_trailing_empty_chunk():
    chunks = chunk_text(" ".join(f"w{i}" for i in range(20)), max_words=20, overlap=5)
    assert len(chunks) == 1


@pytest.mark.parametrize("max_words,overlap", [(0, 0), (10, 10), (10, -1), (5, 9)])
def test_invalid_window_rejected(max_words, overlap):
    with pytest.raises(ValueError):
        chunk_text("a b c", max_words=max_words, overlap=overlap)


