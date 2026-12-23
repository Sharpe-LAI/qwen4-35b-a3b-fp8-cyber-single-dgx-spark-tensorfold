#!/usr/bin/env python3
"""Benchmark TensorFold and optional vLLM endpoints and print Markdown tables.

Default workload:
  - TensorFold MTP on and off;
  - decode prose and Python at concurrency 1, 2, 3, and 4;
  - prefill at 4K, 8K, 16K, 32K, 64K, and 128K;
  - temperature 1, thinking on, top_k 20;
  - three decode repetitions and one prefill repetition by default.

Optional vLLM endpoints can be supplied for an MTP-on and/or MTP-off baseline.
Only the Python standard library is required. Progress goes to stderr so stdout
contains Markdown that can be pasted directly into README.md.
"""
from __future__ import annotations

import argparse
import concurrent.futures
from dataclasses import dataclass
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request


@dataclass
class Result:
    completion_tokens: int
    prompt_tokens: int
    ttft_seconds: float
    elapsed_seconds: float
    text: str


@dataclass
class Target:
    backend: str  # "tensorfold" or "vllm"
    mode: str  # "on" or "off" (MTP state of the endpoint)
    url: str
    model: str
    api_key: str | None


DEFAULT_WORKLOADS = ["prose", "python"]
DEFAULT_CONTEXTS = [4096, 8192, 16384, 32768, 65536, 131072]


def request_headers(api_key: str | None, stream: bool = True) -> dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if stream else "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def stream_chat(
    base: str,
    payload: dict,
    api_key: str | None,
    timeout: float,
    expected_prompt_tokens: int = 0,
) -> Result:
    """Run one streaming request and return token counts and TTFT.

    TensorFold and vLLM normally return SSE. If a proxy returns a regular JSON
    response, the final response is used as a fallback and TTFT is the total
    request time.
    """
    body = dict(payload)
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    request = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=request_headers(api_key),
        method="POST",
    )
    started = time.perf_counter()
    ttft: float | None = None
    completion_tokens = 0
    prompt_tokens = 0
    text_parts: list[str] = []

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            content_type = response.headers.get("Content-Type", "")
            if "text/event-stream" not in content_type:
                raw = response.read()
                data = json.loads(raw.decode("utf-8"))
                usage = data.get("usage") or {}
                completion_tokens = int(usage.get("completion_tokens") or 0)
                prompt_tokens = int(usage.get("prompt_tokens") or 0)
                choices = data.get("choices") or []
                if choices:
                    message = choices[0].get("message") or {}
                    text_parts.append(message.get("content") or "")
                    text_parts.append(message.get("reasoning_content") or "")
                ttft = time.perf_counter() - started
            else:
                for raw_line in response:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_text = line[5:].strip()
                    if data_text == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_text)
                    except json.JSONDecodeError:
                        continue
                    usage = chunk.get("usage") or {}
                    if usage.get("completion_tokens") is not None:
                        completion_tokens = int(usage["completion_tokens"])
                    if usage.get("prompt_tokens") is not None:
                        prompt_tokens = int(usage["prompt_tokens"])
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content") or delta.get("reasoning_content") or ""
                    if piece:
                        text_parts.append(piece)
                        if ttft is None:
                            ttft = time.perf_counter() - started
                    if delta.get("tool_calls") and ttft is None:
                        ttft = time.perf_counter() - started
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc

    elapsed = time.perf_counter() - started
    if ttft is None:
        ttft = elapsed
    text = "".join(text_parts)
    if completion_tokens <= 0:
        # Some compatible servers omit usage in streams. This fallback is
        # explicitly documented in the generated report.
        completion_tokens = max(1, len(text.split()))
    if prompt_tokens <= 0:
        prompt_tokens = expected_prompt_tokens
    return Result(completion_tokens, prompt_tokens, ttft, elapsed, text)


def payload_for(
    args: argparse.Namespace,
    messages: list[dict],
    max_tokens: int,
    target: Target,
) -> dict:
    if target.backend == "vllm":
        # vLLM MTP state is a server configuration, not a request field.
        payload = {
            "model": target.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "ignore_eos": True,
        }
        if not args.no_thinking:
            payload["reasoning_effort"] = args.reasoning_effort
        return payload

    thinking = not args.no_thinking
    chat_kwargs: dict[str, object] = {"enable_thinking": thinking}
    if thinking:
        chat_kwargs["reasoning_effort"] = args.reasoning_effort
    return {
        "model": target.model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "ignore_eos": True,
        "chat_template_kwargs": chat_kwargs,
        # TensorFold accepts an explicit request-level draft switch.
        "draft": target.mode == "on",
    }


def workload_prompt(workload: str, index: int) -> str:
    if workload == "prose":
        return (
            "Write a concise prose paragraph about unified memory and large "
            f"mixture-of-experts inference. Request {index}."
        )
    if workload == "python":
        return f"""Implement a production-ready, thread-safe TTL cache in Python 3.11+ for request {index}.
Include generic typing, an OrderedDict-based store, per-entry expiration, atomic get/set/delete/clear
operations, safe cleanup, hit/miss/eviction metrics, and optional JSON persistence with atomic file
replacement. Handle malformed data, clock changes, and lock contention. Provide complete docstrings,
type annotations, a usage example, and comprehensive unittest/pytest tests for expiration, concurrency,
serialization, and edge cases. Return substantial complete code and tests, not a short outline or sketch;
continue through all requested sections so the implementation reaches the completion-token limit."""
    raise ValueError(f"Unknown workload: {workload}")


def decode_once(args: argparse.Namespace, index: int, target: Target, workload: str) -> Result:
    prompt = workload_prompt(workload, index)
    return stream_chat(
        target.url,
        payload_for(args, [{"role": "user", "content": prompt}], args.max_tokens, target),
        target.api_key,
        args.timeout,
    )


def decode_level(
    args: argparse.Namespace,
    concurrency: int,
    target: Target,
    workload: str,
) -> tuple[float, float, float]:
    measurements: list[tuple[float, float, float]] = []
    for _ in range(args.runs):
        started = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(decode_once, args, index, target, workload) for index in range(concurrency)]
            results = [future.result() for future in futures]
        wall = time.perf_counter() - started
        aggregate = sum(result.completion_tokens for result in results) / max(wall, 1e-9)
        per_stream = aggregate / concurrency
        ttft_ms = statistics.mean(result.ttft_seconds for result in results) * 1000
        measurements.append((aggregate, per_stream, ttft_ms))
    return tuple(statistics.median(values) for values in zip(*measurements))


def prefill_level(
    args: argparse.Namespace,
    target_tokens: int,
    target: Target,
) -> tuple[float, float, int]:
    prompt = " ".join(f"tok{index}" for index in range(target_tokens)) + "\nReply with OK."
    measurements: list[tuple[float, float, int]] = []
    for _ in range(args.prefill_runs):
        result = stream_chat(
            target.url,
            payload_for(args, [{"role": "user", "content": prompt}], 1, target),
            target.api_key,
            args.timeout,
            expected_prompt_tokens=target_tokens,
        )
        prompt_tokens = result.prompt_tokens or target_tokens
        ttft = max(result.ttft_seconds, 1e-9)
        measurements.append((prompt_tokens / ttft, ttft, prompt_tokens))
    columns = list(zip(*measurements))
    return (
        statistics.median(columns[0]),
        statistics.median(columns[1]),
        int(statistics.median(columns[2])),
    )


def config_parallel() -> int | None:
    """Read PARALLEL from the environment or the selected config file."""
    env_value = os.environ.get("PARALLEL")
    if env_value:
        try:
            return int(env_value)
        except ValueError:
            return None

    root = Path(__file__).resolve().parent.parent
    config_path = os.environ.get("MODEL_CONFIG")
    if not config_path:
        model_config = root / "model-config.env"
        legacy_config = root / ".env"
        config_path = str(model_config if model_config.exists() else legacy_config)
    path = Path(config_path)
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line or line.startswith("#"):
            continue
        key, value = line.split("=", 1)
        if key.strip() != "PARALLEL":
            continue
        value = value.split("#", 1)[0].strip().strip("'\"")
        try:
            return int(value)
        except ValueError:
            return None
    return None


def docker_parallel(container: str) -> int | None:
    """Read the effective --parallel value from the running recipe container."""
    try:
        result = subprocess.run(
            ["docker", "inspect", "-f", "{{json .Config.Cmd}}", container],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        command = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return None
    if not isinstance(command, list):
        return None
    for index, part in enumerate(command):
        if part == "--parallel" and index + 1 < len(command):
            try:
                return int(command[index + 1])
            except (TypeError, ValueError):
                return None
        if isinstance(part, str) and part.startswith("--parallel="):
            try:
                return int(part.split("=", 1)[1])
            except ValueError:
                return None
    return None


def effective_parallel(container: str) -> tuple[int | None, str]:
    value = docker_parallel(container)
    if value is not None:
        return value, f"container {container}"
    value = config_parallel()
    if value is not None:
        return value, "model configuration"
    return None, ""


def check_parallel(args: argparse.Namespace) -> None:
    """Require the server PARALLEL setting to match the largest requested level."""
    if args.skip_parallel_check:
        print("Parallel check skipped", file=sys.stderr)
        return
    required = max(args.concurrency)
    actual, source = effective_parallel(args.container)
    if actual is None:
        raise RuntimeError(
            "Could not determine the server PARALLEL setting. Start the recipe container, "
            "provide model-config.env, or use --skip-parallel-check for a remote server."
        )
    if actual < required or (actual != required and not args.allow_larger_parallel):
        raise RuntimeError(
            f"Server PARALLEL={actual} ({source}) does not match benchmark concurrency up to {required}. "
            f"Set PARALLEL={required} and restart, or use --allow-larger-parallel / --skip-parallel-check."
        )
    print(
        f"Parallel check passed: PARALLEL={actual} ({source}); testing up to {required}",
        file=sys.stderr,
    )


def context_label(tokens: int) -> str:
    if tokens >= 1048576 and tokens % 1048576 == 0:
        return f"{tokens // 1048576}M"
    if tokens >= 1024 and tokens % 1024 == 0:
        return f"{tokens // 1024}K"
    return f"{tokens:,}"


def render_markdown(
    args: argparse.Namespace,
    decode_rows: dict[str, list[tuple[int, tuple[float, float, float]]]] | list[tuple[int, tuple[float, float, float]]],
    prefill_rows: list[tuple[int, tuple[float, float, int]]],
    target: Target | None = None,
) -> str:
    label = args.label
    if target is not None:
        label += f" · {target.backend} MTP {target.mode}"
    thinking = "off" if args.no_thinking else "on"
    lines: list[str] = []
    workload_rows = list(decode_rows.items()) if isinstance(decode_rows, dict) else [("prose", decode_rows)]
    for workload, rows in workload_rows:
        if not rows:
            continue
        if lines:
            lines.append("")
        workload_label = "Prose" if workload == "prose" else "Python" if workload == "python" else workload.capitalize()
        lines.extend(
            [
                f"## Decode ({label}, {workload_label} · temp {args.temperature:g} · thinking {thinking} · top_k {args.top_k})",
                "",
                "| Concurrency | Aggregate tok/s | Per-stream tok/s | TTFT |",
                "|---:|---:|---:|---:|",
            ]
        )
        for concurrency, (aggregate, per_stream, ttft_ms) in rows:
            lines.append(f"| ×{concurrency} | {aggregate:,.1f} | {per_stream:,.1f} | {ttft_ms:,.0f} ms |")

    if prefill_rows:
        if lines:
            lines.append("")
        lines.extend(
            [
                f"## Prefill ({label})",
                "",
                "| Context | Prefill tok/s | TTFT | Prompt tokens |",
                "|---:|---:|---:|---:|",
            ]
        )
        for target_tokens, (rate, ttft, prompt_tokens) in prefill_rows:
            lines.append(
                f"| {context_label(target_tokens)} | {rate:,.1f} | {ttft:.2f} s | {prompt_tokens:,} |"
            )

    lines.extend(
        [
            "",
            "Measured with `tools/benchmark.py`. Aggregate is total completion tokens divided by wall time; "
            "per-stream is aggregate divided by concurrency; TTFT is the mean time to the first streamed "
            "content/reasoning token. Prefill tok/s is prompt tokens divided by TTFT. Decode results use the "
            "median of `--runs`; prefill results use the median of `--prefill-runs`. "
            "If usage is omitted by a compatible server, whitespace token count is a fallback. "
            "TensorFold MTP state is selected per request; vLLM MTP state must be configured on its endpoint.",
            "",
        ]
    )
    return "\n".join(lines)


def detect_api_key() -> str | None:
    """Detect the TensorFold API key without an explicit --api-key.

    Preference order: TENSORFOLD_API_KEY (the key itself), then the API_KEY_FILE
    path, then the key file that start.sh auto-generates under ~/.local/state
    (the recipe's STATE_DIR default). An explicit --api-key wins over all of these.
    """
    env_key = os.environ.get("TENSORFOLD_API_KEY")
    if env_key:
        return env_key
    key_file = os.environ.get("API_KEY_FILE")
    if not key_file:
        key_file = str(Path.home() / ".local" / "state" / "qwen4-cyber-tf" / "api_key")
    try:
        value = Path(key_file).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return value or None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.environ.get("API_URL", "http://127.0.0.1:18300"))
    parser.add_argument("--model", default=os.environ.get("MODEL_NAME", "qwen4-35b-fp8-cyber"))
    parser.add_argument("--label", default="Qwen4-35B-A3B FP8 Cyber", help="Model name used in report headings")
    parser.add_argument(
        "--api-key",
        default=detect_api_key(),
        help="Bearer key for the endpoint; defaults to TENSORFOLD_API_KEY, API_KEY_FILE, "
        "or the generated key in ~/.local/state/qwen4-cyber-tf/api_key",
    )
    parser.add_argument("--mtp", choices=["on", "off", "both"], default="both")
    parser.add_argument("--workloads", nargs="+", choices=["prose", "python"], default=None)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument(
        "--contexts",
        type=int,
        nargs="+",
        default=None,
    )
    parser.add_argument("--runs", type=int, default=3, help="Decode repetitions; report the median")
    parser.add_argument("--prefill-runs", type=int, default=1, help="Prefill repetitions; report the median")
    parser.add_argument("--max-tokens", type=int, default=256, help="Decode completion-token limit")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--reasoning-effort", choices=["low", "high", "max"], default="high")
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--skip-decode", action="store_true")
    parser.add_argument("--skip-prefill", action="store_true")
    parser.add_argument("--timeout", type=float, default=600, help="Per-request timeout in seconds")
    parser.add_argument("--container", default="qwen4-cyber-tf")
    parser.add_argument("--skip-parallel-check", action="store_true")
    parser.add_argument("--allow-larger-parallel", action="store_true")
    parser.add_argument("--vllm-url", default=os.environ.get("VLLM_URL"))
    parser.add_argument("--vllm-no-mtp-url", default=os.environ.get("VLLM_NO_MTP_URL"))
    parser.add_argument("--vllm-model", default=os.environ.get("VLLM_MODEL"))
    parser.add_argument("--vllm-api-key", default=os.environ.get("VLLM_API_KEY"))
    args = parser.parse_args()
    if args.workloads is None:
        args.workloads = DEFAULT_WORKLOADS.copy()
    else:
        args.workloads = list(dict.fromkeys(args.workloads))
    # None selects the safe defaults. An explicit --contexts list may include
    # values above 128K; no larger context is ever added automatically.
    if args.contexts is None:
        args.contexts = DEFAULT_CONTEXTS.copy()
    if args.runs < 1 or args.prefill_runs < 1 or args.max_tokens < 1 or args.timeout <= 0:
        parser.error("--runs, --prefill-runs, --max-tokens, and --timeout must be positive")
    if any(value < 1 for value in args.concurrency + args.contexts):
        parser.error("concurrency and context values must be positive")
    if args.skip_decode and args.skip_prefill:
        parser.error("choose at least one of decode or prefill")
    if args.vllm_url and args.vllm_no_mtp_url:
        if args.vllm_url.rstrip("/") == args.vllm_no_mtp_url.rstrip("/"):
            parser.error("vLLM MTP-on and MTP-off require separate endpoint URLs")
    return args


def main() -> int:
    args = parse_args()
    try:
        check_parallel(args)
        modes = ["on", "off"] if args.mtp == "both" else [args.mtp]
        targets: list[Target] = [
            Target("tensorfold", mode, args.url, args.model, args.api_key or None)
            for mode in modes
        ]
        if args.vllm_url and "on" in modes:
            targets.append(
                Target("vllm", "on", args.vllm_url, args.vllm_model or args.model, args.vllm_api_key or None)
            )
        if args.vllm_no_mtp_url and "off" in modes:
            targets.append(
                Target(
                    "vllm",
                    "off",
                    args.vllm_no_mtp_url,
                    args.vllm_model or args.model,
                    args.vllm_api_key or None,
                )
            )
        if (args.vllm_url or args.vllm_no_mtp_url) and args.mtp == "both":
            if not args.vllm_url:
                print("No vLLM MTP-on endpoint supplied; skipping that baseline", file=sys.stderr)
            if not args.vllm_no_mtp_url:
                print("No vLLM MTP-off endpoint supplied; skipping that baseline", file=sys.stderr)

        reports: list[tuple[Target, dict, list]] = []
        for target in targets:
            decode_rows: dict[str, list[tuple[int, tuple[float, float, float]]]] = {
                workload: [] for workload in args.workloads
            }
            prefill_rows: list[tuple[int, tuple[float, float, int]]] = []
            # Prefill is intentionally run once per engine/MTP target, not once
            # per decode workload.
            if not args.skip_prefill:
                for target_tokens in args.contexts:
                    print(
                        f"Benchmarking {target.backend} MTP {target.mode} prefill {context_label(target_tokens)}...",
                        file=sys.stderr,
                    )
                    prefill_rows.append((target_tokens, prefill_level(args, target_tokens, target)))
            if not args.skip_decode:
                for workload in args.workloads:
                    for concurrency in args.concurrency:
                        print(
                            f"Benchmarking {target.backend} MTP {target.mode} {workload} decode ×{concurrency}...",
                            file=sys.stderr,
                        )
                        decode_rows[workload].append(
                            (concurrency, decode_level(args, concurrency, target, workload))
                        )
            reports.append((target, decode_rows, prefill_rows))
    except (urllib.error.URLError, RuntimeError, ValueError, KeyError, TimeoutError, OSError) as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 1

    print("\n".join(render_markdown(args, rows, prefill, target) for target, rows, prefill in reports))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
