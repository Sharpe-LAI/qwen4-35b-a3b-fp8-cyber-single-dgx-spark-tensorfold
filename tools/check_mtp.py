"""Local TensorFold diagnostic. No external dependencies."""
import json
import os
import secrets
from benchmark import workload_prompt as workload
import statistics
import time
from pathlib import Path
from urllib.request import Request, urlopen


def measure(prompt, draft, limit, key):
    body = dict(model=os.getenv("MODEL_NAME", "qwen4-35b-fp8-cyber"),
                messages=[dict(role="user", content=prompt)],
                max_tokens=limit, temperature=0.7, top_k=20, top_p=1.0,
                chat_template_kwargs=dict(enable_thinking=True, reasoning_effort="high"),
                draft=draft, stream=False, ignore_eos=True)
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    url = "http://127.0.0.1:" + os.getenv("PORT", "18300") + "/v1/chat/completions"
    start = time.monotonic()
    with urlopen(Request(url, json.dumps(body).encode(), headers), timeout=300) as response:
        result = json.load(response)
    usage = result.get("usage") or {}
    runtime = result.get("tensorfold") or {}
    spec = result.get("speculative") or {}
    drafted, accepted = spec.get("drafted"), spec.get("accepted")
    elapsed = time.monotonic() - start
    count = usage.get("completion_tokens")
    return dict(wall_tps=round(count / elapsed, 2) if count else None,
                ttft_s=runtime.get("time_to_first_token"), requested=draft, server=runtime.get("drafts"),
                prompt=usage.get("prompt_tokens"),
                cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                prefill_s=runtime.get("prefill_seconds"),
                output=usage.get("completion_tokens"), decode_tps=runtime.get("tokens_per_second"),
                rounds=spec.get("rounds"), drafted=drafted, accepted=accepted,
                acceptance_pct=round(100*accepted/drafted, 1) if drafted and accepted is not None else None)


if __name__ == "__main__":
    path = Path(os.getenv("API_KEY_FILE", "~/.local/state/qwen4-cyber-tf/api_key")).expanduser()
    key = os.getenv("TENSORFOLD_API_KEY") or (path.read_text().strip() if path.exists() else "")
    for mode in (False, True):
        measure("Warmup. " + workload("prose", 0), mode, 32, key)
    for task in ("prose", "python"):
        rows = []
        for i, mode in enumerate((False, True, True, False, False, True)):
            row = measure(workload(task, i // 2), mode, 256, key)
            rows.append(row)
            print(json.dumps(dict(task=task, **row)), flush=True)
        for mode in (False, True):
            group = [r for r in rows if r["requested"] == mode]
            summary = {}
            for field in ("wall_tps", "decode_tps", "ttft_s", "acceptance_pct"):
                values = [r[field] for r in group if r[field] is not None]
                summary[field] = statistics.median(values) if values else None
            print(json.dumps(dict(median=task, requested=mode, **summary)), flush=True)
    for mode in (False, True):
        prompt = secrets.token_hex(8) + " tree" * 1024 + " Answer OK."
        for run in ("first", "repeat"):
            print(json.dumps(dict(cache_test=run, **measure(prompt, mode, 1, key))), flush=True)
