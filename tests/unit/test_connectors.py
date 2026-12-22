import sqlite3

import httpx
import pytest

from ingest.connectors import (
    ConnectorSyncRunner,
    PermissionMapper,
    RestApiConnector,
    SQLiteConnector,
    SyncStateStore,
)
from retrieval.embed import HashingEmbedder
from retrieval.store import ChunkStore
from security.auth import Identity


def test_permission_mapper_fails_closed_on_unmapped_users_and_roles() -> None:
    mapper = PermissionMapper(group_map={"src_eng": "eng"})
    users, groups = mapper.map_permissions(users=["alice"], source_groups=["src_eng", "unknown_role"])
    assert users == frozenset()  # unmapped user fails closed when allow_direct_users=False (default)
    assert groups == frozenset({"eng"})

    trusted_mapper = PermissionMapper(group_map={"src_eng": "eng"}, allow_direct_users=True)
    u2, g2 = trusted_mapper.map_permissions(users=["alice"], source_groups=["unknown_only"])
    assert u2 == frozenset({"alice"}) and g2 == frozenset()


def test_sqlite_connector_incremental_sync_and_tombstone_deletion(tmp_path) -> None:
    src_db = tmp_path / "source.db"
    conn = sqlite3.connect(src_db)
    conn.execute(
        "CREATE TABLE docs (id TEXT PRIMARY KEY, tenant_id TEXT, title TEXT, body TEXT, users TEXT, groups TEXT, updated_at TEXT, deleted INTEGER)"
    )
    conn.execute(
        "INSERT INTO docs VALUES ('d1', 't1', 'Doc 1', 'alpha beta gamma', 'alice', 'src_eng', '2026-01-01T00:00:00Z', 0)"
    )
    conn.execute(
        "INSERT INTO docs VALUES ('d2', 't1', 'Doc 2', 'delta epsilon', '', 'src_eng', '2026-01-01T00:01:00Z', 0)"
    )
    conn.commit()

    mapper = PermissionMapper(group_map={"src_eng": "eng"})
    connector = SQLiteConnector(
        source_id="crm_db",
        db_path=src_db,
        query="SELECT id, tenant_id, title, body, users, groups, updated_at, deleted FROM docs WHERE updated_at > ? ORDER BY updated_at ASC",
        permission_mapper=mapper,
    )
    state = SyncStateStore(tmp_path / "sync_state.db")
    store = ChunkStore(HashingEmbedder())
    runner = ConnectorSyncRunner(store, state)

    res1 = runner.sync(connector)
    assert res1.upserted == 2
    assert res1.deleted == 0
    assert store.chunk_count("t1") == 2

    # Second run with no changes -> skips everything via cursor/hash
    res2 = runner.sync(connector)
    assert res2.upserted == 0 and res2.deleted == 0

    # Mark d2 deleted as tombstone and update d1
    conn.execute("UPDATE docs SET deleted = 1, updated_at = '2026-01-02T00:00:00Z' WHERE id = 'd2'")
    conn.execute("UPDATE docs SET body = 'alpha updated', updated_at = '2026-01-02T00:01:00Z' WHERE id = 'd1'")
    conn.commit()
    conn.close()

    res3 = runner.sync(connector)
    assert res3.upserted == 1
    assert res3.deleted == 1
    assert state.is_tombstoned("crm_db", "t1", "d2")
    assert store.chunk_count("t1") == 1

    alice = Identity("t1", "alice", frozenset({"eng"}))
    visible_ids = {c.doc_id for c in store.visible(alice)}
    assert visible_ids == {"d1"}


def test_rest_api_connector_uses_ssrf_safe_fetch_and_canonical_format(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "next_cursor": "cur_2",
                "items": [
                    {
                        "id": "api_1",
                        "tenant_id": "t1",
                        "title": "API Doc",
                        "text": "rest api canonical document",
                        "users": ["alice"],
                        "groups": ["src_sec"],
                        "updated_at": "2026-01-01T00:00:00Z",
                        "deleted": False,
                    }
                ],
            },
        )

    def resolver(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]
    mapper = PermissionMapper(group_map={"src_sec": "sec"})
    connector = RestApiConnector(
        source_id="wiki_api",
        endpoint="https://api.example/v1/changes",
        permission_mapper=mapper,
        resolver=resolver,
        transport=httpx.MockTransport(handler),
    )
    state = SyncStateStore(tmp_path / "state.db")
    store = ChunkStore(HashingEmbedder())
    runner = ConnectorSyncRunner(store, state)

    res = runner.sync(connector)
    assert res.upserted == 1
    assert state.cursor("wiki_api") == "cur_2"
    alice = Identity("t1", "alice", frozenset({"sec"}))
    assert [c.doc_id for c in store.visible(alice)] == ["api_1"]


def test_connector_sync_runner_rejects_disallowed_tenant(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "items": [
                    {
                        "id": "evil_1",
                        "tenant_id": "other_tenant",
                        "title": "X",
                        "text": "cross tenant injection",
                        "users": [],
                        "groups": ["src_sec"],
                        "updated_at": "2026-01-01T00:00:00Z",
                    }
                ]
            },
        )

    connector = RestApiConnector(
        source_id="wiki_api",
        endpoint="https://api.example/v1/changes",
        permission_mapper=PermissionMapper(group_map={"src_sec": "sec"}),
        resolver=lambda h, p: ["93.184.216.34"],
        transport=httpx.MockTransport(handler),
    )
    runner = ConnectorSyncRunner(
        ChunkStore(HashingEmbedder()),
        SyncStateStore(tmp_path / "state.db"),
        allowed_tenants=frozenset({"t1"}),
    )
    with pytest.raises(ValueError, match="tenant_id"):
        runner.sync(connector)


def test_connector_empty_text_deletes_old_doc_and_validates_schema(tmp_path) -> None:
    store = ChunkStore(HashingEmbedder())
    store.upsert("t1", "d1", "stale content", acl_groups=["eng"])
    state = SyncStateStore(tmp_path / "state.db")

    def empty_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "items": [
                    {
                        "id": "d1",
                        "tenant_id": "t1",
                        "title": "",
                        "text": "   ",
                        "users": [],
                        "groups": ["src_eng"],
                        "updated_at": "2026-01-03T00:00:00Z",
                    }
                ]
            },
        )

    connector = RestApiConnector(
        source_id="wiki",
        endpoint="https://api.example/changes",
        permission_mapper=PermissionMapper(group_map={"src_eng": "eng"}),
        resolver=lambda h, p: ["93.184.216.34"],
        transport=httpx.MockTransport(empty_handler),
    )
    runner = ConnectorSyncRunner(store, state)
    res = runner.sync(connector)
    assert res.deleted == 1
    assert store.chunk_count("t1") == 0

    def bad_schema_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"items": "not-a-list"})

    bad_conn = RestApiConnector(
        source_id="wiki2",
        endpoint="https://api.example/changes",
        resolver=lambda h, p: ["93.184.216.34"],
        transport=httpx.MockTransport(bad_schema_handler),
    )
    with pytest.raises(ValueError, match="items"):
        bad_conn.fetch_changes(None)
    state.close()


def test_connectors_partition_cursor_prevalidate_batch_fail_closed_and_strict_schema(tmp_path) -> None:
    from ingest.connectors import CanonicalDocument, PlatformConnectorRunnerAdapter, compute_content_hash

    state = SyncStateStore(tmp_path / "part.db")
    state.set_cursor("shared", "c1", tenant_id="t1")
    assert state.cursor("shared", tenant_id="t1") == "c1"
    assert state.cursor("shared", tenant_id="t2") is None

    # Pre-validation: batch [doc_t1, doc_t2] must write ZERO docs when t2 is disallowed, and must not log 't2'.
    class MixedConnector:
        source_id = "mixed"

        def fetch_changes(self, since_cursor):
            return [
                CanonicalDocument("mixed", "d1", "t1", "T", "alpha text", frozenset({"a"}), frozenset(), "1", compute_content_hash("T", "alpha text", frozenset({"a"}), frozenset())),
                CanonicalDocument("mixed", "d2", "secret_tenant", "T", "evil", frozenset({"a"}), frozenset(), "2", compute_content_hash("T", "evil", frozenset({"a"}), frozenset())),
            ], "2"

    store = ChunkStore(HashingEmbedder())
    runner = ConnectorSyncRunner(store, state, allowed_tenants=frozenset({"t1"}))
    with pytest.raises(ValueError, match="disallowed"):
        runner.sync(MixedConnector())
    assert store.chunk_count("t1") == 0
    err_row = state._conn.execute("SELECT error FROM sync_jobs WHERE source_id = 'mixed'").fetchone()
    assert err_row is not None and "secret_tenant" not in (err_row[0] or "")

    # PlatformConnectorRunnerAdapter fails closed when wrapped runner has allowed_tenants=None and no ownership map.
    open_runner = ConnectorSyncRunner(store, state, allowed_tenants=None)
    adapter = PlatformConnectorRunnerAdapter(open_runner, {"mixed": MixedConnector()})
    with pytest.raises(PermissionError):
        adapter.sync(tenant_id="t1", connector_name="mixed", config={})

    # RestApiConnector rejects dict users/groups, non-string next_cursor, and string "false" deleted.
    def dict_users_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"items": [{"id": "x", "tenant_id": "t1", "text": "hi", "users": {"alice": False}}]})

    bad_users = RestApiConnector("r1", "https://api.example/c", resolver=lambda h, p: ["93.184.216.34"], transport=httpx.MockTransport(dict_users_handler))
    with pytest.raises(ValueError, match="users"):
        bad_users.fetch_changes(None)

    def bad_cursor_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"next_cursor": 123, "items": []})

    bad_cur = RestApiConnector("r2", "https://api.example/c", resolver=lambda h, p: ["93.184.216.34"], transport=httpx.MockTransport(bad_cursor_handler))
    with pytest.raises(ValueError, match="next_cursor"):
        bad_cur.fetch_changes(None)

    def str_deleted_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"items": [{"id": "x", "tenant_id": "t1", "text": "hi", "deleted": "false"}]})

    str_del = RestApiConnector("r3", "https://api.example/c", resolver=lambda h, p: ["93.184.216.34"], transport=httpx.MockTransport(str_deleted_handler))
    docs, _ = str_del.fetch_changes(None)
    assert docs[0].deleted is False
    state.close()

