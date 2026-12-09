"""Production OIDC / JWKS authentication and FastAPI login router.

Replaces HRE_DEMO_MODE=1 token minting for multi-user deployments:
- Verifies RS256 / ES256 / PS256 tokens via the IdP JWKS URI.
- Optionally falls back to HS256 service tokens when hs256_secret is configured.
- Derives identity exclusively from cryptographic token claims (AGENTS.md Invariant 1).
"""

from __future__ import annotations

import os
import secrets
import time
from dataclasses import dataclass
from typing import Any, Final
from urllib.parse import urlencode

import httpx
import jwt
from fastapi import APIRouter, Cookie, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from jwt import PyJWKClient

_DEFAULT_TENANT_CLAIM: Final[str] = "tenant_id"
_DEFAULT_GROUPS_CLAIM: Final[str] = "groups"
_DEFAULT_ROLES_CLAIM: Final[str] = "roles"
_ALLOWED_ASYMMETRIC_ALGS: Final[frozenset[str]] = frozenset(
    {"RS256", "RS384", "RS512", "ES256", "ES384", "ES512", "PS256"}
)
_MAX_PENDING_STATES: Final[int] = 1024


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
    default_tenant: str = ""

    @classmethod
    def from_env(cls) -> OIDCConfig | None:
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
            default_tenant=os.getenv("HRE_OIDC_DEFAULT_TENANT", "").strip(),
        )


@dataclass(frozen=True, slots=True)
class VerifiedPrincipal:
    """Verified caller identity extracted strictly from a signed JWT."""

    user_id: str
    tenant_id: str
    groups: frozenset[str]
    roles: frozenset[str]
    auth_scheme: str = "oidc"


def _claim_as_str_set(claims: dict[str, Any], key: str) -> frozenset[str]:
    val = claims.get(key)
    if val is None:
        return frozenset()
    if isinstance(val, str):
        return frozenset(p.strip() for p in val.split(",") if p.strip())
    if isinstance(val, (list, tuple, set, frozenset)):
        return frozenset(str(x).strip() for x in val if str(x).strip())
    return frozenset()


class OIDCVerifier:
    """Verifies OIDC JWTs via JWKS and optionally falls back to HS256 service tokens."""

    def __init__(
        self,
        oidc_config: OIDCConfig | None,
        *,
        hs256_secret: str | None = None,
        jwk_client: Any | None = None,
    ) -> None:
        self.config = oidc_config
        self.hs256_secret = hs256_secret
        self._jwk_client: Any | None = (
            jwk_client if jwk_client is not None else (PyJWKClient(oidc_config.jwks_uri) if oidc_config else None)
        )

    def _principal_from_claims(self, claims: dict[str, Any], scheme: str) -> VerifiedPrincipal:
        sub = str(claims.get("sub", "")).strip()
        if not sub:
            raise ValueError("Token missing required 'sub' claim.")

        tenant_key = self.config.tenant_claim if self.config else _DEFAULT_TENANT_CLAIM
        groups_key = self.config.groups_claim if self.config else _DEFAULT_GROUPS_CLAIM
        roles_key = self.config.roles_claim if self.config else _DEFAULT_ROLES_CLAIM

        tenant_id = str(claims.get(tenant_key) or (self.config.default_tenant if self.config else "")).strip()
        if not tenant_id:
            raise ValueError(f"Token missing required tenant claim {tenant_key!r}.")

        groups = _claim_as_str_set(claims, groups_key)
        roles = _claim_as_str_set(claims, roles_key) or frozenset({"user"})
        return VerifiedPrincipal(
            user_id=sub,
            tenant_id=tenant_id,
            groups=groups,
            roles=roles,
            auth_scheme=scheme,
        )

    def verify(self, token: str) -> VerifiedPrincipal:
        """Verify either an asymmetric OIDC JWT or an HS256 service JWT."""
        header = jwt.get_unverified_header(token)
        alg = str(header.get("alg", "")).upper()

        if alg in _ALLOWED_ASYMMETRIC_ALGS:
            if self.config is None or self._jwk_client is None:
                raise ValueError("OIDC verifier is not configured for asymmetric tokens.")
            signing_key = self._jwk_client.get_signing_key_from_jwt(token)
            raw_claims: dict[str, Any] = jwt.decode(
                token,
                signing_key.key,
                algorithms=[alg],
                audience=self.config.audience,
                issuer=self.config.issuer,
                options={"require": ["exp", "sub"]},
            )
            return self._principal_from_claims(raw_claims, scheme="oidc")

        if alg == "HS256":
            if not self.hs256_secret or len(self.hs256_secret) < 32:
                raise ValueError("HS256 secret (32+ chars) is not configured.")
            raw_claims = jwt.decode(
                token,
                self.hs256_secret,
                algorithms=["HS256"],
                options={"require": ["exp", "sub"]},
            )
            return self._principal_from_claims(raw_claims, scheme="hs256")

        raise ValueError(f"Unsupported JWT algorithm: {alg!r}")


def create_oidc_auth_router(verifier: OIDCVerifier) -> APIRouter:
    """Create /auth/* routes for browser OIDC Authorization Code login."""
    router = APIRouter(prefix="/auth", tags=["auth"])
    pending_states: dict[str, float] = {}

    @router.get("/config")
    async def auth_config() -> dict[str, Any]:
        cfg = verifier.config
        return {
            "oidc_enabled": bool(cfg and cfg.client_id and cfg.authorization_endpoint),
            "demo_mode": os.getenv("HRE_DEMO_MODE", "0") == "1",
            "production_mode": os.getenv("HRE_PRODUCTION", "0") == "1",
            "issuer": cfg.issuer if cfg else None,
        }

    @router.get("/login")
    async def login() -> RedirectResponse:
        cfg = verifier.config
        if not cfg or not cfg.client_id or not cfg.authorization_endpoint or not cfg.redirect_uri:
            raise HTTPException(status_code=501, detail="OIDC browser login is not configured.")
        now = time.time()
        expired = [k for k, exp in pending_states.items() if exp < now]
        for k in expired:
            pending_states.pop(k, None)
        while len(pending_states) >= _MAX_PENDING_STATES:
            oldest_key = next(iter(pending_states))
            pending_states.pop(oldest_key, None)
        state = secrets.token_urlsafe(24)
        pending_states[state] = now + 300.0
        params = urlencode(
            {
                "response_type": "code",
                "client_id": cfg.client_id,
                "redirect_uri": cfg.redirect_uri,
                "scope": "openid profile email",
                "state": state,
            }
        )
        return RedirectResponse(f"{cfg.authorization_endpoint}?{params}", status_code=302)

    @router.get("/callback")
    async def callback(code: str, state: str) -> RedirectResponse:
        cfg = verifier.config
        if not cfg or not cfg.token_endpoint or not cfg.client_id:
            raise HTTPException(status_code=501, detail="OIDC token endpoint is not configured.")
        expiry = pending_states.pop(state, None)
        if expiry is None or expiry < time.time():
            raise HTTPException(status_code=400, detail="Invalid or expired OIDC state parameter.")

        async with httpx.AsyncClient(timeout=15.0) as client:
            tok_resp = await client.post(
                cfg.token_endpoint,
                data={
                    "grant_type": "authorization_code",
                    "code": code,
                    "redirect_uri": cfg.redirect_uri,
                    "client_id": cfg.client_id,
                    "client_secret": cfg.client_secret,
                },
                headers={"Accept": "application/json"},
            )
        if tok_resp.status_code >= 400:
            raise HTTPException(status_code=401, detail="Failed to exchange authorization code with IdP.")
        tokens = tok_resp.json()
        raw_jwt = str(tokens.get("access_token") or tokens.get("id_token") or "")
        if not raw_jwt:
            raise HTTPException(status_code=401, detail="IdP response missing JWT.")

        try:
            verifier.verify(raw_jwt)
        except Exception as exc:
            raise HTTPException(status_code=401, detail=f"IdP token verification failed: {exc}") from exc

        redirect = RedirectResponse("/", status_code=302)
        redirect.set_cookie(
            key="hre_session",
            value=raw_jwt,
            httponly=True,
            secure=cfg.redirect_uri.startswith("https://"),
            samesite="lax",
            max_age=3600,
        )
        return redirect

    @router.get("/me")
    async def current_user(
        request: Request,
        hre_session: str | None = Cookie(default=None),
    ) -> dict[str, Any]:
        auth_header = request.headers.get("authorization", "")
        token = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else hre_session
        if not token:
            raise HTTPException(status_code=401, detail="Not authenticated.")
        try:
            principal = verifier.verify(token)
        except Exception as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        return {
            "user_id": principal.user_id,
            "tenant_id": principal.tenant_id,
            "groups": sorted(principal.groups),
            "roles": sorted(principal.roles),
            "auth_scheme": principal.auth_scheme,
        }

    @router.post("/logout")
    async def logout(response: Response) -> dict[str, bool]:
        response.delete_cookie("hre_session")
        return {"logged_out": True}

    return router
