#!/usr/bin/env python3
"""Check greedy drafted/serial parity against a running server.

Usage: python3 tools/check.py --url http://127.0.0.1:18300 --drafted
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request


def post(base: str, model: str, draft: bool, max_tokens: int, api_key: str | None) -> str:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Explain unified memory in two concise sentences."}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_p": 1.0,
        "draft": draft,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.loads(response.read().decode("utf-8"))
    message = result["choices"][0]["message"]
    return (message.get("content") or "") + (message.get("reasoning_content") or "")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.environ.get("API_URL", "http://127.0.0.1:18300"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--drafted", action="store_true", help="Also compare a drafted reply with draft:false")
    parser.add_argument("--api-key", default=os.environ.get("TENSORFOLD_API_KEY"))
    args = parser.parse_args()
    base = args.url.rstrip("/")
    plain = post(base, args.model, False, args.max_tokens, args.api_key or None)
    print("Serial greedy request passed")
    if args.drafted:
        drafted = post(base, args.model, True, args.max_tokens, args.api_key or None)
        if drafted != plain:
            print("FAIL: drafted and serial greedy replies differ", file=sys.stderr)
            return 1
        print("PASS: drafted and serial greedy replies match")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # Keep the command useful in scripts and CI logs.
        print(f"Check failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
