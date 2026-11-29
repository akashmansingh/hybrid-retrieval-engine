import pytest

from core.config import Settings


def test_settings_require_secret(monkeypatch):
    monkeypatch.delenv("TENANTRAG_JWT_SECRET", raising=False)
    with pytest.raises(RuntimeError):
        Settings.from_env()


def test_settings_read_env(monkeypatch):
    monkeypatch.setenv("TENANTRAG_JWT_SECRET", "s")
    monkeypatch.setenv("TENANTRAG_CANDIDATE_K", "77")
    monkeypatch.setenv("TENANTRAG_CACHE_TTL_S", "2.5")
    monkeypatch.setenv("TENANTRAG_ANSWER_K", "3")
    s = Settings.from_env()
    assert (s.jwt_secret, s.candidate_k, s.cache_ttl_s, s.answer_k) == ("s", 77, 2.5, 3)


def test_with_overrides_without_mutating():
    s = Settings(jwt_secret="x")
    t = s.with_(rrf_k=10)
    assert (s.rrf_k, t.rrf_k) == (60, 10)
