#!/usr/bin/env python3
"""Small standard-library smoke test for a running TensorFold server."""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request


def get_json(url: str, api_key: str | None = None) -> dict:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def post_json(url: str, payload: dict, api_key: str | None = None) -> dict:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.loads(response.read().decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.environ.get("API_URL", "http://127.0.0.1:18300"))
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--api-key", default=os.environ.get("TENSORFOLD_API_KEY"))
    args = parser.parse_args()
    base = args.url.rstrip("/")
    api_key = args.api_key or None

    model = args.model
    if not model:
        models = get_json(base + "/v1/models", api_key)
        model = models["data"][0]["id"]

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with OK only."}],
        "max_tokens": args.max_tokens,
        "temperature": 0,
    }
    result = post_json(base + "/v1/chat/completions", payload, api_key)
    choices = result.get("choices") or []
    if not choices:
        raise RuntimeError(f"Server returned no choices: {result}")
    message = choices[0].get("message") or {}
    text = message.get("content") or message.get("reasoning_content") or ""
    if not text.strip():
        raise RuntimeError(f"Server returned an empty smoke-test response: {result}")
    usage = result.get("usage") or {}
    print(f"Smoke test passed for {model}: {text.strip()[:80]!r} ({usage.get('completion_tokens', '?')} tokens)")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (urllib.error.URLError, KeyError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"Smoke test failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
