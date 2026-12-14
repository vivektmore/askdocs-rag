"""Post-deploy smoke test: checks /health, /documents, grounded /ask, and out-of-scope refusal."""

import argparse
import sys
import time

import httpx


def wait_for_health(base_url: str, timeout_s: int) -> None:
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        try:
            resp = httpx.get(f"{base_url}/health", timeout=10.0)
            if resp.status_code == 200 and resp.json().get("status") == "ok":
                return
            last_err = f"status={resp.status_code} body={resp.text[:120]}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(3)
    raise SystemExit(f"/health did not recover within {timeout_s}s ({last_err})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test a running Policy Desk deployment.")
    parser.add_argument("--url", required=True, help="Base URL, e.g. http://localhost:8000")
    parser.add_argument("--timeout", type=int, default=60, help="Seconds to wait for /health")
    args = parser.parse_args()
    base = args.url.rstrip("/")

    wait_for_health(base, args.timeout)

    docs = httpx.get(f"{base}/documents", timeout=15.0)
    docs.raise_for_status()
    doc_count = len(docs.json().get("documents", []))
    if doc_count < 1:
        raise SystemExit("expected at least 1 seeded document")

    grounded = httpx.post(
        f"{base}/ask",
        json={"question": "What is the pet deposit for two cats?", "strategy": "section-hybrid"},
        timeout=30.0,
    )
    grounded.raise_for_status()
    g_body = grounded.json()
    if g_body.get("refused") or not g_body.get("citations"):
        raise SystemExit(f"expected grounded answer with citations, got: {g_body}")

    refusal = httpx.post(
        f"{base}/ask",
        json={
            "question": "Can I get a home mortgage pre-approval through Swanvik?",
            "strategy": "section-hybrid",
        },
        timeout=30.0,
    )
    refusal.raise_for_status()
    r_body = refusal.json()
    if not r_body.get("refused"):
        raise SystemExit(f"expected refusal for out-of-scope question, got: {r_body}")

    print(f"smoke test ok: {doc_count} docs, grounded answer cited, out-of-scope refused")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"smoke test failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
