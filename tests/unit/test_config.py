import pytest

from core.config import Settings

LONG_SECRET = "a-test-secret-that-is-at-least-32-bytes"


def test_settings_require_secret(monkeypatch):
    monkeypatch.delenv("TENANTRAG_JWT_SECRET", raising=False)
    with pytest.raises(RuntimeError):
        Settings.from_env()


def test_settings_read_env(monkeypatch):
    monkeypatch.setenv("TENANTRAG_JWT_SECRET", LONG_SECRET)
    monkeypatch.setenv("TENANTRAG_CANDIDATE_K", "77")
    monkeypatch.setenv("TENANTRAG_CACHE_TTL_S", "2.5")
    monkeypatch.setenv("TENANTRAG_ANSWER_K", "3")
    s = Settings.from_env()
    assert (s.jwt_secret, s.candidate_k, s.cache_ttl_s, s.answer_k) == (LONG_SECRET, 77, 2.5, 3)


def test_with_overrides_without_mutating():
    s = Settings(jwt_secret="x")
    t = s.with_(rrf_k=10)
    assert (s.rrf_k, t.rrf_k) == (60, 10)


def test_short_secret_is_refused_at_startup(monkeypatch):
    monkeypatch.setenv("TENANTRAG_JWT_SECRET", "x" * 31)
    with pytest.raises(RuntimeError, match="at least 32"):
        Settings.from_env()
    monkeypatch.setenv("TENANTRAG_JWT_SECRET", "x" * 32)
    assert Settings.from_env().jwt_secret == "x" * 32


def test_secret_never_appears_in_repr_or_str():
    s = Settings(jwt_secret="super-secret-value")
    assert "super-secret-value" not in repr(s) and "super-secret-value" not in str(s)


@pytest.mark.parametrize("alg", ["none", "NONE", "RS256", "", "hs256"])
def test_only_hmac_sha2_algorithms_are_allowed(alg):
    with pytest.raises(ValueError, match="jwt_alg"):
        Settings(jwt_secret="x", jwt_alg=alg)


@pytest.mark.parametrize("alg", ["HS256", "HS384", "HS512"])
def test_hmac_algorithms_accepted(alg):
    assert Settings(jwt_secret="x", jwt_alg=alg).jwt_alg == alg
