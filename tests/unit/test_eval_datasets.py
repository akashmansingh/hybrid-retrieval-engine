import json

import pytest

from eval.datasets import DatasetError, load_beir, make_smoke_dataset


def write_beir(root, qrels_rows=None, split="test"):
    (root / "qrels").mkdir(parents=True)
    corpus = [
        {"_id": "d1", "title": "Vitamin D", "text": "Vitamin D supports bone health."},
        {"_id": "d2", "title": "", "text": "Body only document."},
        {"_id": "d3", "title": "Title only", "text": ""},
        {"_id": "d4", "title": "", "text": ""},
    ]
    (root / "corpus.jsonl").write_text("\n".join(json.dumps(r) for r in corpus), encoding="utf-8")
    queries = [{"_id": "q1", "text": "bone health"}, {"_id": "q2", "text": "unjudged"}, {"_id": "q3", "text": "zero gain only"}]
    (root / "queries.jsonl").write_text("\n".join(json.dumps(r) for r in queries), encoding="utf-8")
    rows = qrels_rows or ["q1\td1\t1", "q1\td2\t2", "q3\td1\t0", "q9\td1\t1", "q1\tmissing\t1"]
    (root / "qrels" / f"{split}.tsv").write_text("query-id\tcorpus-id\tscore\n" + "\n".join(rows) + "\n", encoding="utf-8")


def test_load_beir_builds_docs_queries_and_qrels(tmp_path):
    write_beir(tmp_path)
    ds = load_beir(tmp_path)
    assert ds.docs["d1"] == "Vitamin D. Vitamin D supports bone health."
    assert ds.docs["d2"] == "Body only document." and ds.docs["d3"] == "Title only"
    assert "d4" not in ds.docs, "empty documents are dropped"
    assert ds.queries == {"q1": "bone health"}, "unjudged, zero-gain and unknown-query rows are excluded"
    assert ds.qrels == {"q1": {"d1": 1.0, "d2": 2.0}}, "qrels pointing at missing docs are ignored"
    assert ds.info() == {"name": tmp_path.name, "n_docs": 3, "n_queries": 1}


def test_max_queries_takes_the_first_sorted_ids(tmp_path):
    write_beir(tmp_path, ["q3\td1\t1", "q1\td1\t1"])
    assert list(load_beir(tmp_path, max_queries=1).queries) == ["q1"]


def test_other_splits(tmp_path):
    write_beir(tmp_path, ["q1\td1\t1"], split="dev")
    assert load_beir(tmp_path, split="dev").qrels == {"q1": {"d1": 1.0}}
    with pytest.raises(DatasetError):
        load_beir(tmp_path, split="test")


def test_missing_files_and_empty_datasets_raise_clear_errors(tmp_path):
    with pytest.raises(DatasetError, match="missing"):
        load_beir(tmp_path / "nope")
    write_beir(tmp_path, ["q9\td1\t1"])
    with pytest.raises(DatasetError, match="no queries"):
        load_beir(tmp_path)


def test_malformed_jsonl_raises_dataset_error(tmp_path):
    write_beir(tmp_path)
    (tmp_path / "corpus.jsonl").write_text("{not json", encoding="utf-8")
    with pytest.raises(DatasetError):
        load_beir(tmp_path)


def test_malformed_qrels_and_negative_max_queries_raise_dataset_error(tmp_path):
    write_beir(tmp_path, ["q1\td1\tnot-a-number"])
    with pytest.raises(DatasetError):
        load_beir(tmp_path)
    good = tmp_path / "good"
    write_beir(good)
    with pytest.raises(DatasetError, match="non-negative"):
        load_beir(good, max_queries=-1)


def test_smoke_dataset_is_deterministic_and_well_formed():
    a, b = make_smoke_dataset(seed=7), make_smoke_dataset(seed=7)
    assert (a.docs, a.queries, a.qrels) == (b.docs, b.queries, b.qrels)
    assert make_smoke_dataset(seed=8).docs != a.docs
    assert len(a.docs) == 200 and len(a.queries) == 40
    for qid, rel in a.qrels.items():
        assert qid in a.queries and len(rel) == 1 and set(rel) <= set(a.docs)


def test_smoke_query_words_come_from_its_relevant_doc():
    ds = make_smoke_dataset(seed=3)
    qid = next(iter(ds.queries))
    doc_words = set(ds.docs[next(iter(ds.qrels[qid]))].split())
    assert len(set(ds.queries[qid].split()) & doc_words) >= 2
