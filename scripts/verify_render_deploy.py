"""Quick smoke check against a deployed Render URL (or local server).

Usage:
    python scripts/verify_render_deploy.py https://hybrid-retrieval-engine.onrender.com
"""

from __future__ import annotations

import sys

import httpx


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python scripts/verify_render_deploy.py <base_url>")
        return 2

    base_url = sys.argv[1].rstrip("/")
    with httpx.Client(base_url=base_url, timeout=30.0, follow_redirects=True) as client:
        r_health = client.get("/health")
        print(f"GET /health -> {r_health.status_code} {r_health.text[:160]}")
        if r_health.status_code != 200:
            return 1

        r_status = client.get("/ui/api/status")
        print(f"GET /ui/api/status -> {r_status.status_code} {r_status.text[:240]}")

        r_auth = client.get("/auth/config")
        print(f"GET /auth/config -> {r_auth.status_code} {r_auth.text[:240]}")

        r_home = client.get("/")
        print(f"GET / -> {r_home.status_code} ({len(r_home.content)} bytes)")
        if r_home.status_code != 200:
            return 1

    print("Live deployment smoke check PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
