"""Fixtures for the end-to-end suite."""

from __future__ import annotations

import httpx
import pytest

from helpers import BASE_URL, REQUIRED, Api, Tenant, new_tenant


@pytest.fixture(scope="session")
def api():
    client = httpx.Client(base_url=BASE_URL, timeout=60.0)
    try:
        r = client.get("/health")
        r.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        msg = f"Hybrid Retrieval Engine API not reachable at {BASE_URL}: {exc}"
        client.close()
        if REQUIRED:
            pytest.fail(msg)
        pytest.skip(msg)
    yield Api(client)
    client.close()


@pytest.fixture()
def tenant() -> Tenant:
    return Tenant(new_tenant("a"))


@pytest.fixture()
def other_tenant() -> Tenant:
    return Tenant(new_tenant("b"))
