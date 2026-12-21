"""The selectivity study's world: one tenant, nested random prefixes of the corpus as the readable set."""

from __future__ import annotations

from itertools import pairwise

import pytest

from eval.datasets import make_smoke_dataset
from eval.selectivity import build_selectivity_world
from security.acl import can_read

LEVELS = (0.01, 0.1, 0.5, 1.0)


@pytest.fixture(scope="module")
def dataset():
    return make_smoke_dataset(seed=13, n_docs=200, n_queries=40)


@pytest.fixture(scope="module")
def world(dataset):
    return build_selectivity_world(dataset, LEVELS, seed=13)


def test_acl_metadata_agrees_with_independent_ground_truth_for_every_doc_level_and_query(dataset, world) -> None:
    for level in LEVELS:
        for qid in dataset.queries:
            who = world.identity(level, qid)
            for doc_id in dataset.docs:
                by_metadata = can_read(who, world.tenant, frozenset(), world.groups_of_doc[doc_id])
                assert by_metadata == world.permitted(level, qid, doc_id), (level, qid, doc_id)


def test_every_relevant_document_is_readable_at_every_level(dataset, world) -> None:
    for level in LEVELS:
        for qid, gains in dataset.qrels.items():
            assert all(world.permitted(level, qid, d) for d, g in gains.items() if g > 0)


def test_readable_fraction_tracks_the_nominal_level(dataset, world) -> None:
    n = len(dataset.docs)
    for level in LEVELS:
        for qid, gains in dataset.qrels.items():
            floor = max(1, round(level * n)) / n
            extra = sum(g > 0 for g in gains.values()) / n  # relevant docs outside the prefix are added on top
            assert floor <= world.selectivity(level, qid) <= floor + extra + 1e-9


def test_full_level_makes_everything_readable(dataset, world) -> None:
    qid = next(iter(dataset.queries))
    assert world.selectivity(1.0, qid) == 1.0


def test_readable_prefixes_are_nested_across_levels(world) -> None:
    sets = [world.prefix_docs(level) for level in sorted(LEVELS)]
    for smaller, larger in pairwise(sets):
        assert smaller <= larger


def test_same_seed_gives_the_same_world_and_a_different_seed_a_different_one(dataset) -> None:
    a = build_selectivity_world(dataset, LEVELS, seed=13)
    b = build_selectivity_world(dataset, LEVELS, seed=13)
    c = build_selectivity_world(dataset, LEVELS, seed=14)
    assert a.groups_of_doc == b.groups_of_doc
    assert a.groups_of_doc != c.groups_of_doc


def test_documents_carry_few_groups_not_one_per_query(dataset, world) -> None:
    for doc_id in dataset.docs:
        relevant_to = sum(doc_id in rel for rel in world.relevant.values())
        assert len(world.groups_of_doc[doc_id]) <= len(LEVELS) + relevant_to


def test_outsider_and_intruder_identities_are_denied_by_the_acl_metadata(dataset, world) -> None:
    qid = next(iter(dataset.queries))
    outsider, intruder = world.outsider(), world.intruder(1.0, qid)
    for doc_id in dataset.docs:
        groups = world.groups_of_doc[doc_id]
        assert not can_read(outsider, world.tenant, frozenset(), groups)
        assert not can_read(intruder, world.tenant, frozenset(), groups)  # same groups, wrong tenant
