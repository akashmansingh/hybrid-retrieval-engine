"""Production OIDC / JWKS authentication and FastAPI login router.

Replaces HRE_DEMO_MODE=1 token minting for multi-user deployments:
- Verifies RS256 / ES256 / PS256 tokens via the IdP JWKS URI.
- Optionally accepts HMAC service tokens when hs256_secret is configured.
- Derives identity exclusively from cryptographic token claims (AGENTS.md Invariant 1).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import math
import os
import secrets
import time
from dataclasses import dataclass
from typing import Any, Final
from urllib.parse import urlencode, urlsplit

import httpx
import jwt
from fastapi import APIRouter, Cookie, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from jwt import PyJWKClient

from core.config import ALLOWED_JWT_ALGS, MIN_SECRET_CHARS
from security.auth import Identity, MAX_CLAIM_LIST_LEN, _valid_id
from security.demo_guard import is_demo_mode, is_production_mode

_DEFAULT_TENANT_CLAIM: Final[str] = "tenant_id"
_DEFAULT_GROUPS_CLAIM: Final[str] = "groups"
_DEFAULT_ROLES_CLAIM: Final[str] = "roles"
_ALLOWED_ASYMMETRIC_ALGS: Final[frozenset[str]] = frozenset(
    {"RS256", "RS384", "RS512", "ES256", "ES384", "ES512", "PS256"}
)
_LOOPBACK_HOSTS: Final[frozenset[str]] = frozenset({"localhost", "127.0.0.1", "::1"})
_MAX_PENDING_STATES: Final[int] = 1024
_STATE_TTL_S: Final[float] = 300.0
_MAX_COOKIE_AGE_S: Final[int] = 3600


def _validate_oidc_url(url: str, name: str) -> str:
    """Require https:// for OIDC endpoints (loopback http allowed only outside production)."""
    parsed = urlsplit(url)
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError(f"{name} has an invalid port.") from exc
    if not parsed.hostname or parsed.username or parsed.password or parsed.fragment:
        raise ValueError(f"{name} must be a valid URL without credentials or fragments.")
    if parsed.scheme == "https":
        return url
    if parsed.scheme == "http" and parsed.hostname.lower() in _LOOPBACK_HOSTS and not is_production_mode():
        return url
    raise ValueError(f"{name} must use https:// (got scheme {parsed.scheme!r}).")


def _pkce_challenge(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _sha256_hex(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _is_jwt_shape(token: str) -> bool:
    parts = token.split(".")
    return len(parts) == 3 and all(parts)


@dataclass(frozen=True, slots=True)
class OIDCConfig:
    """Environment-driven OIDC provider settings."""

    issuer: str
    audience: str
    jwks_uri: str
    client_id: str = ""
    client_secret: str = ""
    authorization_endpoint: str = ""
    token_endpoint: str = ""
    redirect_uri: str = ""
    tenant_claim: str = _DEFAULT_TENANT_CLAIM
    groups_claim: str = _DEFAULT_GROUPS_CLAIM
    roles_claim: str = _DEFAULT_ROLES_CLAIM

    def __post_init__(self) -> None:
        if not self.issuer or not self.audience:
            raise ValueError("OIDC issuer and audience are required.")
        if self.issuer.startswith(("http://", "https://")):
            _validate_oidc_url(self.issuer, "issuer")
        _validate_oidc_url(self.jwks_uri, "jwks_uri")
        if self.authorization_endpoint:
            _validate_oidc_url(self.authorization_endpoint, "authorization_endpoint")
        if self.token_endpoint:
            _validate_oidc_url(self.token_endpoint, "token_endpoint")
        if self.redirect_uri:
            _validate_oidc_url(self.redirect_uri, "redirect_uri")

    @classmethod
    def from_env(cls) -> OIDCConfig | None:
        if os.getenv("HRE_OIDC_DEFAULT_TENANT", "").strip():
            raise ValueError(
                "HRE_OIDC_DEFAULT_TENANT is forbidden; tenant_id must come strictly from the verified JWT claim."
            )
        issuer = os.getenv("HRE_OIDC_ISSUER", "").strip()
        audience = os.getenv("HRE_OIDC_AUDIENCE", "").strip()
        if not issuer or not audience:
            return None
        jwks_uri = os.getenv("HRE_OIDC_JWKS_URI", "").strip()
        if not jwks_uri:
            jwks_uri = issuer.rstrip("/") + "/.well-known/jwks.json"
        return cls(
            issuer=issuer,
            audience=audience,
            jwks_uri=jwks_uri,
            client_id=os.getenv("HRE_OIDC_CLIENT_ID", "").strip(),
            client_secret=os.getenv("HRE_OIDC_CLIENT_SECRET", "").strip(),
            authorization_endpoint=os.getenv("HRE_OIDC_AUTH_ENDPOINT", "").strip(),
            token_endpoint=os.getenv("HRE_OIDC_TOKEN_ENDPOINT", "").strip(),
            redirect_uri=os.getenv("HRE_OIDC_REDIRECT_URI", "").strip(),
            tenant_claim=os.getenv("HRE_OIDC_TENANT_CLAIM", _DEFAULT_TENANT_CLAIM).strip(),
            groups_claim=os.getenv("HRE_OIDC_GROUPS_CLAIM", _DEFAULT_GROUPS_CLAIM).strip(),
            roles_claim=os.getenv("HRE_OIDC_ROLES_CLAIM", _DEFAULT_ROLES_CLAIM).strip(),
        )


@dataclass(frozen=True, slots=True)
class VerifiedPrincipal:
    """Verified caller identity extracted strictly from a signed JWT."""

    user_id: str
    tenant_id: str
    groups: frozenset[str]
    roles: frozenset[str]
    auth_scheme: str = "oidc"
    exp: float | None = None

    def to_identity(self) -> Identity:
        return Identity(
            tenant_id=self.tenant_id,
            user_id=self.user_id,
            groups=self.groups,
            roles=self.roles,
        )


@dataclass(frozen=True, slots=True)
class _PendingAuth:
    expires_at: float
    binding_hash: str
    code_verifier: str
    nonce: str


def _claim_as_str_set(claims: dict[str, Any], key: str) -> frozenset[str]:
    val = claims.get(key)
    if val is None:
        return frozenset()
    if isinstance(val, str):
        items = [p.strip() for p in val.split(",") if p.strip()]
    elif isinstance(val, (list, tuple, set, frozenset)):
        if len(val) > MAX_CLAIM_LIST_LEN:
            raise ValueError(f"Token claim {key!r} exceeds maximum length.")
        if not all(isinstance(x, str) for x in val):
            raise ValueError(f"Token claim {key!r} entries must be strings.")
        items = [x for x in val]
    else:
        raise ValueError(f"Token claim {key!r} must be a string or list of strings.")
    if len(items) > MAX_CLAIM_LIST_LEN:
        raise ValueError(f"Token claim {key!r} exceeds maximum length.")
    if not all(_valid_id(item) for item in items):
        raise ValueError(f"Token claim {key!r} contains an invalid identifier.")
    return frozenset(items)


class OIDCVerifier:
    """Verifies OIDC JWTs via JWKS and optionally accepts HMAC service tokens."""

    def __init__(
        self,
        oidc_config: OIDCConfig | None,
        *,
        hs256_secret: str | None = None,
        hs256_alg: str = "HS256",
        hs256_issuer: str | None = None,
        hs256_audience: str | None = None,
        jwk_client: Any | None = None,
    ) -> None:
        if hs256_alg not in ALLOWED_JWT_ALGS:
            raise ValueError(f"Unsupported HMAC algorithm: {hs256_alg!r}")
        self.config = oidc_config
        self.hs256_secret = hs256_secret
        self.hs256_alg = hs256_alg
        self.hs256_issuer = hs256_issuer
        self.hs256_audience = hs256_audience
        self._jwk_client: Any | None = (
            jwk_client
            if jwk_client is not None
            else (
                PyJWKClient(oidc_config.jwks_uri, timeout=5, max_cached_keys=16)
                if oidc_config
                else None
            )
        )

    def _principal_from_claims(self, claims: dict[str, Any], scheme: str) -> VerifiedPrincipal:
        raw_sub = claims.get("sub")
        if not isinstance(raw_sub, str) or not _valid_id(raw_sub):
            raise ValueError("Token missing valid 'sub' claim.")

        tenant_key = self.config.tenant_claim if self.config else _DEFAULT_TENANT_CLAIM
        groups_key = self.config.groups_claim if self.config else _DEFAULT_GROUPS_CLAIM
        roles_key = self.config.roles_claim if self.config else _DEFAULT_ROLES_CLAIM

        raw_tenant = claims.get(tenant_key)
        if not isinstance(raw_tenant, str) or not _valid_id(raw_tenant):
            raise ValueError(f"Token missing valid tenant claim {tenant_key!r}.")

        raw_exp = claims.get("exp")
        if isinstance(raw_exp, bool) or not isinstance(raw_exp, (int, float)) or not math.isfinite(float(raw_exp)):
            raise ValueError("Token missing valid 'exp' claim.")

        groups = _claim_as_str_set(claims, groups_key)
        roles = _claim_as_str_set(claims, roles_key) or frozenset({"user"})
        return VerifiedPrincipal(
            user_id=raw_sub,
            tenant_id=raw_tenant,
            groups=groups,
            roles=roles,
            auth_scheme=scheme,
            exp=float(raw_exp),
        )

    def verify(
        self,
        token: str,
        *,
        allow_hs256: bool = True,
        expected_nonce: str | None = None,
    ) -> VerifiedPrincipal:
        """Verify either an asymmetric OIDC JWT or an HMAC service JWT."""
        try:
            header = jwt.get_unverified_header(token)
        except jwt.PyJWTError as exc:
            raise ValueError("Malformed JWT header.") from exc

        alg = header.get("alg")
        if not isinstance(alg, str):
            raise ValueError("Missing JWT algorithm header.")
        alg_upper = alg.upper()

        tenant_key = self.config.tenant_claim if self.config else _DEFAULT_TENANT_CLAIM

        if alg_upper in _ALLOWED_ASYMMETRIC_ALGS:
            if self.config is None or self._jwk_client is None:
                raise ValueError("OIDC verifier is not configured for asymmetric tokens.")
            try:
                signing_key = self._jwk_client.get_signing_key_from_jwt(token)
                raw_claims: dict[str, Any] = jwt.decode(
                    token,
                    signing_key.key,
                    algorithms=[alg_upper],
                    audience=self.config.audience,
                    issuer=self.config.issuer,
                    options={"require": ["exp", "sub", tenant_key]},
                )
            except jwt.MissingRequiredClaimError as exc:
                raise ValueError(f"Token missing required claim {exc.claim!r}.") from exc
            except jwt.PyJWTError as exc:
                raise ValueError("Invalid or expired token.") from exc
            scheme = "oidc"
        elif alg_upper == self.hs256_alg:
            if not allow_hs256:
                raise ValueError("HS256 tokens are not permitted in this flow.")
            if (
                not self.hs256_secret
                or not self.hs256_secret.strip()
                or self.hs256_secret != self.hs256_secret.strip()
                or len(self.hs256_secret) < MIN_SECRET_CHARS
            ):
                raise ValueError("HMAC secret (32+ chars) is not configured.")
            required = ["exp", "sub", tenant_key]
            decode_kwargs: dict[str, Any] = {
                "algorithms": [self.hs256_alg],
                "options": {"require": required},
            }
            if self.hs256_audience:
                required.append("aud")
                decode_kwargs["audience"] = self.hs256_audience
            if self.hs256_issuer:
                required.append("iss")
                decode_kwargs["issuer"] = self.hs256_issuer
            try:
                raw_claims = jwt.decode(token, self.hs256_secret, **decode_kwargs)
            except jwt.MissingRequiredClaimError as exc:
                raise ValueError(f"Token missing required claim {exc.claim!r}.") from exc
            except jwt.PyJWTError as exc:
                raise ValueError("Invalid or expired token.") from exc
            scheme = "hs256"
        else:
            raise ValueError(f"Unsupported JWT algorithm: {alg_upper!r}")

        if expected_nonce is not None:
            raw_nonce = raw_claims.get("nonce")
            if not isinstance(raw_nonce, str) or not hmac.compare_digest(raw_nonce, expected_nonce):
                raise ValueError("Invalid or missing token nonce.")

        return self._principal_from_claims(raw_claims, scheme=scheme)


def _extract_request_token(request: Request, hre_session: str | None) -> str | None:
    """Return Bearer token if Authorization header is present (never falling back to cookie)."""
    auth_headers = request.headers.getlist("authorization")
    if auth_headers:
        if len(auth_headers) != 1:
            return None
        value = auth_headers[0].strip()
        parts = value.split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip()
        return None
    if hre_session and hre_session.strip():
        return hre_session.strip()
    return None


def create_oidc_auth_router(verifier: OIDCVerifier) -> APIRouter:
    """Create /auth/* routes for browser OIDC Authorization Code login with PKCE."""
    router = APIRouter(prefix="/auth", tags=["auth"])
    pending_states: dict[str, _PendingAuth] = {}

    def _cookie_secure() -> bool:
        return bool(verifier.config and verifier.config.redirect_uri.startswith("https://"))

    @router.get("/config")
    async def auth_config() -> dict[str, Any]:
        cfg = verifier.config
        return {
            "oidc_enabled": bool(cfg and cfg.client_id and cfg.authorization_endpoint),
            "demo_mode": is_demo_mode(),
            "production_mode": is_production_mode(),
            "issuer": cfg.issuer if cfg else None,
        }

    @router.get("/login")
    async def login() -> RedirectResponse:
        cfg = verifier.config
        if not cfg or not cfg.client_id or not cfg.authorization_endpoint or not cfg.redirect_uri:
            raise HTTPException(status_code=501, detail="OIDC browser login is not configured.")
        now = time.time()
        expired = [k for k, entry in pending_states.items() if entry.expires_at < now]
        for k in expired:
            pending_states.pop(k, None)
        if len(pending_states) >= _MAX_PENDING_STATES:
            raise HTTPException(
                status_code=429,
                detail="Too many pending login attempts; please try again shortly.",
            )
        state = secrets.token_urlsafe(24)
        binding = secrets.token_urlsafe(32)
        code_verifier = secrets.token_urlsafe(32)
        nonce = secrets.token_urlsafe(24)
        pending_states[state] = _PendingAuth(
            expires_at=now + _STATE_TTL_S,
            binding_hash=_sha256_hex(binding),
            code_verifier=code_verifier,
            nonce=nonce,
        )
        params = urlencode(
            {
                "response_type": "code",
                "client_id": cfg.client_id,
                "redirect_uri": cfg.redirect_uri,
                "scope": "openid profile email",
                "state": state,
                "nonce": nonce,
                "code_challenge": _pkce_challenge(code_verifier),
                "code_challenge_method": "S256",
            }
        )
        sep = "&" if "?" in cfg.authorization_endpoint else "?"
        redirect = RedirectResponse(f"{cfg.authorization_endpoint}{sep}{params}", status_code=302)
        redirect.set_cookie(
            key="hre_oidc_state",
            value=binding,
            httponly=True,
            secure=_cookie_secure(),
            samesite="lax",
            max_age=int(_STATE_TTL_S),
            path="/auth",
        )
        return redirect

    @router.get("/callback")
    async def callback(
        code: str,
        state: str,
        hre_oidc_state: str | None = Cookie(default=None),
    ) -> RedirectResponse:
        cfg = verifier.config
        if not cfg or not cfg.token_endpoint or not cfg.client_id:
            raise HTTPException(status_code=501, detail="OIDC token endpoint is not configured.")
        if not code or not state or not hre_oidc_state:
            raise HTTPException(status_code=400, detail="Invalid or expired OIDC state parameter.")

        pending = pending_states.get(state)
        now = time.time()
        if pending is None:
            raise HTTPException(status_code=400, detail="Invalid or expired OIDC state parameter.")
        if pending.expires_at < now:
            pending_states.pop(state, None)
            raise HTTPException(status_code=400, detail="Invalid or expired OIDC state parameter.")
        if not hmac.compare_digest(pending.binding_hash, _sha256_hex(hre_oidc_state)):
            raise HTTPException(status_code=400, detail="Invalid or expired OIDC state parameter.")
        pending_states.pop(state, None)

        try:
            async with httpx.AsyncClient(timeout=15.0, trust_env=False, follow_redirects=False) as client:
                tok_resp = await client.post(
                    cfg.token_endpoint,
                    data={
                        "grant_type": "authorization_code",
                        "code": code,
                        "redirect_uri": cfg.redirect_uri,
                        "client_id": cfg.client_id,
                        "client_secret": cfg.client_secret,
                        "code_verifier": pending.code_verifier,
                    },
                    headers={"Accept": "application/json"},
                )
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail="Failed to exchange authorization code with IdP.") from exc

        if tok_resp.status_code != 200:
            raise HTTPException(status_code=401, detail="Failed to exchange authorization code with IdP.")

        try:
            tokens = tok_resp.json()
        except ValueError as exc:
            raise HTTPException(status_code=401, detail="Invalid token response from IdP.") from exc
        if not isinstance(tokens, dict):
            raise HTTPException(status_code=401, detail="Invalid token response from IdP.")

        id_token = tokens.get("id_token")
        access_token = tokens.get("access_token")
        if not isinstance(id_token, str) or not id_token:
            raise HTTPException(status_code=401, detail="IdP response missing id_token.")

        try:
            id_principal = verifier.verify(id_token, allow_hs256=False, expected_nonce=pending.nonce)
            session_token = id_token
            session_principal = id_principal
            if isinstance(access_token, str) and access_token and _is_jwt_shape(access_token):
                access_principal = verifier.verify(access_token, allow_hs256=False)
                if (
                    access_principal.user_id != id_principal.user_id
                    or access_principal.tenant_id != id_principal.tenant_id
                ):
                    raise ValueError("Token subject or tenant mismatch.")
                session_token = access_token
                session_principal = access_principal
        except Exception as exc:
            raise HTTPException(status_code=401, detail="IdP token verification failed.") from exc

        if session_principal.exp is None:
            raise HTTPException(status_code=401, detail="IdP token verification failed.")
        remaining = int(session_principal.exp - time.time())
        if remaining <= 0:
            raise HTTPException(status_code=401, detail="IdP token verification failed.")
        max_age = min(remaining, _MAX_COOKIE_AGE_S)

        redirect = RedirectResponse("/", status_code=302)
        redirect.delete_cookie(
            key="hre_oidc_state",
            httponly=True,
            secure=_cookie_secure(),
            samesite="lax",
            path="/auth",
        )
        redirect.set_cookie(
            key="hre_session",
            value=session_token,
            httponly=True,
            secure=_cookie_secure(),
            samesite="lax",
            max_age=max_age,
            path="/",
        )
        return redirect

    @router.get("/me")
    async def current_user(
        request: Request,
        hre_session: str | None = Cookie(default=None),
    ) -> dict[str, Any]:
        token = _extract_request_token(request, hre_session)
        if not token:
            raise HTTPException(status_code=401, detail="Not authenticated.")
        try:
            principal = verifier.verify(token)
        except Exception as exc:
            raise HTTPException(status_code=401, detail="Invalid or expired token.") from exc
        return {
            "user_id": principal.user_id,
            "tenant_id": principal.tenant_id,
            "groups": sorted(principal.groups),
            "roles": sorted(principal.roles),
            "auth_scheme": principal.auth_scheme,
        }

    @router.post("/logout")
    async def logout(response: Response) -> dict[str, bool]:
        response.delete_cookie(
            key="hre_session",
            httponly=True,
            secure=_cookie_secure(),
            samesite="lax",
            path="/",
        )
        return {"logged_out": True}

    return router
