import pytest

from core.config import Settings

LONG_SECRET = "a-test-secret-that-is-at-least-32-bytes"


def test_settings_require_secret(monkeypatch):
    monkeypatch.delenv("HRE_JWT_SECRET", raising=False)
    with pytest.raises(RuntimeError):
        Settings.from_env()


def test_settings_read_env(monkeypatch):
    monkeypatch.setenv("HRE_JWT_SECRET", LONG_SECRET)
    monkeypatch.setenv("HRE_CANDIDATE_K", "77")
    monkeypatch.setenv("HRE_CACHE_TTL_S", "2.5")
    monkeypatch.setenv("HRE_ANSWER_K", "3")
    s = Settings.from_env()
    assert (s.jwt_secret, s.candidate_k, s.cache_ttl_s, s.answer_k) == (LONG_SECRET, 77, 2.5, 3)


def test_with_overrides_without_mutating():
    s = Settings(jwt_secret="x")
    t = s.with_(rrf_k=10)
    assert (s.rrf_k, t.rrf_k) == (60, 10)


def test_short_secret_is_refused_at_startup(monkeypatch):
    monkeypatch.setenv("HRE_JWT_SECRET", "x" * 31)
    with pytest.raises(RuntimeError, match="at least 32"):
        Settings.from_env()
    monkeypatch.setenv("HRE_JWT_SECRET", "x" * 32)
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


def test_settings_from_env_reads_jwt_alg_and_rejects_invalid(monkeypatch):
    monkeypatch.setenv("HRE_JWT_SECRET", "s" * 64)
    monkeypatch.setenv("HRE_JWT_ALG", "HS512")
    assert Settings.from_env().jwt_alg == "HS512"
    monkeypatch.setenv("HRE_JWT_ALG", "RS256")
    with pytest.raises(ValueError, match="jwt_alg"):
        Settings.from_env()


@pytest.mark.parametrize("secret", [" " * 32, " " + "x" * 32, "x" * 32 + " "])
def test_blank_or_padded_secret_is_refused(monkeypatch, secret):
    monkeypatch.setenv("HRE_JWT_SECRET", secret)
    with pytest.raises(RuntimeError, match="HRE_JWT_SECRET"):
        Settings.from_env()


def test_empty_optional_paths_become_none(monkeypatch):
    monkeypatch.setenv("HRE_JWT_SECRET", LONG_SECRET)
    monkeypatch.setenv("HRE_COORDINATOR_DB_PATH", "  ")
    monkeypatch.setenv("HRE_WEB_SEARCH_URL", "")
    s = Settings.from_env()
    assert s.coordinator_db_path is None
    assert s.web_search_url is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"candidate_k": 0},
        {"max_query_terms": -1},
        {"max_chunks_per_tenant": 0},
        {"rerank_n": 0},
        {"answer_k": 0},
        {"rrf_k": 0},
        {"chunk_words": 0},
        {"chunk_overlap": -1},
        {"chunk_overlap": 120},
        {"cache_ttl_s": 0.0},
        {"cache_ttl_s": float("nan")},
        {"cache_ttl_s": float("inf")},
        {"cache_size": -1},
        {"stage_timeout_s": -1.0},
        {"memory_turns": -1},
        {"web_search_timeout_s": 0.0},
        {"web_search_max_bytes": 0},
    ],
)
def test_invalid_numeric_bounds_are_rejected(kwargs):
    with pytest.raises(ValueError):
        Settings(jwt_secret="x", **kwargs)


@pytest.mark.parametrize(
    "alg,too_short,ok_len",
    [
        ("HS384", 47, 48),
        ("HS512", 63, 64),
    ],
)
def test_secret_min_bytes_scales_with_hmac_alg(monkeypatch, alg, too_short, ok_len):
    monkeypatch.setenv("HRE_JWT_ALG", alg)
    monkeypatch.setenv("HRE_JWT_SECRET", "x" * too_short)
    with pytest.raises(RuntimeError, match=str(ok_len)):
        Settings.from_env()
    monkeypatch.setenv("HRE_JWT_SECRET", "x" * ok_len)
    assert Settings.from_env().jwt_alg == alg


def test_bool_int_and_invalid_web_fetch_pages_rejected(monkeypatch):
    with pytest.raises(ValueError):
        Settings(jwt_secret="x", candidate_k=True)
    with pytest.raises(ValueError):
        Settings(jwt_secret="x", stage_timeout_s=1e6)
    monkeypatch.setenv("HRE_JWT_SECRET", LONG_SECRET)
    monkeypatch.setenv("HRE_WEB_FETCH_PAGES", "on")
    with pytest.raises(RuntimeError, match="HRE_WEB_FETCH_PAGES"):
        Settings.from_env()


