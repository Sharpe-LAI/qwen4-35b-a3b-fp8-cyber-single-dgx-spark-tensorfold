# Qwen4-35B-A3B FP8 Cyber on one DGX Spark / GX10 with TensorFold

Serve **Qwen4-35B-A3B FP8 Cyber** — an FP8 conversion of the Oathburn-abliterated
`qwen4_moe` MoE checkpoint (`sharpe-nl/Qwen4-35B-A3B-FP8-Cyber`, quantized from
`sharpe-nl/Qwen4-35B-A3B-Cyber`, itself abliterated from `Qwen/Qwen4-35B-A3B`) — on a
single NVIDIA DGX Spark / GX10 (GB10, SM12.1, 128 GB unified memory) with the
TensorFold native CUDA server.

The abliteration was performed in-house with Oathburn on a DGX Spark, starting from the
original `Qwen/Qwen4-35B-A3B` weights; controlling the whole pipeline end to end
guarantees that no malicious or third-party components have been introduced into the
distributed model.

## ⚠️ Disclaimer: read before use

> **This model is abliterated: its safety alignment has been substantially reduced.** It
> will comply with many harmful, unethical, offensive, or illegal requests that the
> original Qwen4-35B-A3B would refuse.
>
> - It is released strictly for legitimate research: interpretability, AI safety and
>   refusal-mechanism study, red teaming, and robustness evaluation.
> - You assume full responsibility for how you use it and for everything it generates.
>   Add your own safety, moderation and abuse-prevention layers before any deployment.
> - Use must comply with the Apache License 2.0 inherited from the base model, and with
>   all applicable law.
> - The authors accept no liability for misuse. Its outputs do not reflect the views of
>   the uploaders or of the Qwen team.

This repository is an all-in-one recipe: Docker build, Hugging Face download, model
configuration, start/stop/status scripts, an OpenAI-compatible API, offline bundling, and
validation. Model weights are downloaded at runtime and are never stored in Git.

> **Compatibility note.** This recipe builds TensorFold's native CUDA server with the
> [FlashNext patch](patches/flashnext.patch) from [MiaAI-Lab](CREDITS.md). Its
> `qwen4` family (Flash Next) serves the checkpoint's FP8 block-quantized weights
> directly — the family parses the checkpoint's `quantization_config` (`fp8`,
> 128×128 weight blocks, dynamic activations, `modules_to_not_convert` exclusions).
> The checkpoint is an **abliterated** variant: its weights were modified with an
> Oathburn LoRA-based process to remove refusal behaviour, so outputs differ from the
> base Qwen4 model and it is not affiliated with or endorsed by the Qwen Team. This
> recipe is a community integration, not an official Qwen or NVIDIA support statement.
> The checkpoint carries a built-in one-layer hybrid MTP head, which is the default
> drafting mode (`DRAFTS=mtp`); the optional external DFlash2 drafter
> (`RadixArk/Qwen4-35B-A3B-Dflash2`) was trained on the base non-abliterated model and
> is experimental on this variant.

## Contents

- [Disclaimer: read before use](#disclaimer-read-before-use)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Uninstall](#uninstall)
- [Configuration](#configuration)
- [Memory fit check](#memory-fit-check)
- [Start arguments](#start-arguments)
- [API access](#api-access)
- [Offline workflow](#offline-workflow)
- [Benchmarking](#benchmarking)
- [Measured results](#measured-results)
- [Validation](#validation)
- [Troubleshooting](#troubleshooting)
- [Versioning](#versioning)
- [Licenses](#licenses)

## Requirements

- One DGX Spark / GX10 with GB10 / SM12.1 and 128 GB unified memory.
- Linux on aarch64, Docker, and the NVIDIA Container Toolkit / runtime.
- An NVIDIA driver supported by the pinned TensorFold release (R580 or newer).
- ~80 GB free disk for the checkpoint (FP8), plus space for the Docker image.
- Network access to Hugging Face and the pinned build dependencies on the first run.

## Quick start

```bash
# Optional: print the exact command without building, downloading, or starting.
DRY_RUN=1 ./start.sh

# First run: build the image, download the checkpoint, start, and smoke-test.
./start.sh

# Later operations.
./status.sh
./start.sh restart
./stop.sh
```

- The API listens on `0.0.0.0:18300` and is reachable at `http://<spark-address>:18300/v1`
  **when an API key is supplied**. The local health check uses `http://127.0.0.1:18300`.
- The first build is slow because it compiles the SM12.1 CUDA kernels.
- The checkpoint is approximately **56 GiB** on disk.

## Uninstall

`./uninstall.sh` removes the resources this recipe owns: the container, the Docker image, the
downloaded model weights, and the state/log directories. It only touches resources created by
this recipe — **other Hugging Face models in the same cache are never removed**.

```bash
./uninstall.sh --dry-run   # preview what would be removed (removes nothing)
./uninstall.sh              # asks for confirmation before deleting
./uninstall.sh --yes        # skip the confirmation prompt
```

Options: `--keep-weights` keeps the ~56 GiB download for a later reinstall; `--keep-image`
keeps the Docker image. The CUDA kernel cache and any offline bundle files/directories are left
in place; the script prints their locations for optional manual cleanup.

## Configuration

Edit **`model-config.env`** to change the model and serving settings. It is gitignored
because it can hold an API key. A tracked template lives at `model-config.env.example`.

```bash
cp model-config.env.example model-config.env
# edit model-config.env, then:
./start.sh restart
```

**Precedence** (highest to lowest):

1. Environment variables, e.g. `PORT=19000 ./start.sh`.
2. `model-config.env` in the repository (or `.env` as a legacy fallback).
3. Built-in defaults in `scripts/config.sh`.

Select another file explicitly with `MODEL_CONFIG=/path/to/file ./start.sh`.

### Defaults

| Setting | Default | Notes |
|---|---|---|
| `MODEL_ID` | `sharpe-nl/Qwen4-35B-A3B-FP8-Cyber` | FP8 conversion of the abliterated Qwen4-35B-A3B-Cyber checkpoint (see the compatibility note). |
| `MODEL_REVISION` | `eac20ddd0362f26b32f4a6beca0fa5bb26f17109` | Pinned snapshot; empty follows cached `main`. |
| `DRAFTS` | `mtp` | `mtp` built-in MTP head (default) · `0` none · `dflash2` experimental external drafter. |
| `DRAFTER_ID` | `RadixArk/Qwen4-35B-A3B-Dflash2` | Only used with `DRAFTS=dflash2`; trained on the base non-abliterated model. |
| `DRAFTER_REVISION` | `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8` | Pinned DFlash2 snapshot. |
| `HOST` | `0.0.0.0` | Non-loopback bind requires an API key; use `127.0.0.1` for local-only. |
| `PORT` | `18300` | HTTP API port. |
| `SERVED_NAME` | `qwen4-35b-fp8-cyber` | Model id advertised by the API. |
| `CONTEXT` | `1048576` | Prompt+reply window, 1–1048576; lower to save memory. |
| `PARALLEL` | `1` | Concurrent streams, 1–8; more streams use more memory. |
| `PROMPT_CACHE_GIB` | `16` | Prompt-cache budget in GiB. |
| `MAX_TOKENS` | `32768` | Default completion limit; requests may override. |
| `TEMPERATURE` | `1.0` | Default sampling temperature; `0` is greedy. |
| `TOP_P` | `1.0` | Default nucleus sampling. |
| `TOP_K` | `0` | Default top-k; `0` disables it. |
| `TENSORFOLD_API_KEY` | empty | Empty generates a key on first real start. |
| `API_KEY_FILE` | `$HOME/.local/state/qwen4-cyber-tf/api_key` | Generated key file, mode `600`. |
| `AUTO_GENERATE_API_KEY` | `1` | `1` generates a key for non-loopback binds. |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `8` | Memory reserve passed to TensorFold. |
| `HF_HUB_OFFLINE` | `0` | `1` forces offline and blocks repair. |
| `HF_TOKEN` | unset | Optional; a warning is shown if absent. |
| `WAIT_TIMEOUT` | `1800` | Health-check timeout (seconds). |
| `STOP_TIMEOUT` | `30` | Graceful stop timeout (seconds). |
| `FOREGROUND` | `0` | `1` follows logs and exits with the server. |
| `DRY_RUN` | `0` | `1` prints the Docker command only. |
| `PREPARE` | `auto` | `0` skips preparation; otherwise runs it. |
| `MEM_CHECK` | `1` | `1` runs the host memory preflight. |
| `MEM_NEED_GIB` | `100` | Estimated host memory needed by the preflight. |
| `HF_CACHE` | `$HOME/.cache/huggingface` | HF cache mounted read-only into the container. |
| `KERNEL_CACHE` | `$HOME/.cache/tensorfold-qwen4-cyber-flashnext-v1` | CUDA kernel cache mounted at `/cache`. |
| `STATE_DIR` | `$HOME/.local/state/qwen4-cyber-tf` | Locks, generated key, runtime state. |
| `LOG_DIR` | `$HOME/.cache/tensorfold-qwen4-cyber/logs` | Archived container logs. |
| `CONTAINER_NAME` | `qwen4-cyber-tf` | Docker container name. |
| `IMAGE` | `tensorfold-qwen4-cyber:flashnext-v1-3d0b1b5-sm121` | Docker image name; leave unchanged. |
| `TF_REF` / `TF_SM` | `3d0b1b50…` / `121` | Pinned TensorFold commit and CUDA arch. |
| `BASE_IMAGE` | `nvcr.io/nvidia/pytorch:26.07-py3` | Fallback builder only. The default uses NVIDIA CUDA 13.0.2. |

The full window plus one stream is the requested default. If the Spark runs out of memory,
lower `CONTEXT`, `PROMPT_CACHE_GIB`, or both. `MEM_CHECK=0` does not make an unfitting
configuration safe — see [Memory fit check](#memory-fit-check).

## Memory fit check

`scripts/check_memory.py` sweeps context window against concurrency (x1–x4 by default) and marks
each configuration with a green check (fits) or a red cross (does not fit), then recommends the
largest context that fits at the lowest concurrency. Because the KV cache scales with
context × parallel, the report shows how the largest usable context shrinks as concurrency rises.
It also sweeps the prompt-cache budget (8 GiB and 32 GiB around the 16 GiB default) at a fixed
context/concurrency, since the KV cache and prompt cache compete for the same memory. The
recommendation always stays on the default cache budget.
The estimate separates weights, KV cache, prompt cache, drafter, runtime overhead, and system
reserve.

```bash
python3 scripts/check_memory.py                 # interactive; offers to write model-config.env
python3 scripts/check_memory.py --no-prompt     # report only
python3 scripts/check_memory.py --target-gb 100 # check a different capacity
python3 scripts/check_memory.py --json          # machine-readable output
```

When a configuration is recommended, the script offers to write it to `model-config.env`
(`CONTEXT`, `PARALLEL`, `PROMPT_CACHE_GIB`, `DRAFTS`). If that file already exists, the script
reads it and asks per setting — "Replace `CONTEXT=<existing>` with `CONTEXT=<recommended>`?" —
updating only the settings you accept and preserving comments and every other line. Use
`--write` to apply the four settings to an existing file without asking, or `--config-path` to
choose a different file.

`./start.sh` runs this check automatically the first time you start without a `model-config.env`
(interactive terminals only; skipped for `DRY_RUN=1` and non-interactive starts).

## Start arguments

Extra arguments are forwarded to `tensorfold-native serve` after the defaults, so later
values win:

```bash
./start.sh restart --context 262144
./start.sh restart --parallel 2 --prompt-cache-gib 8
DRAFTS=0 ./start.sh restart                 # disable speculative drafting
DRAFTS=dflash2 ./start.sh restart           # experimental external DFlash2 drafter
FOREGROUND=1 ./start.sh                     # follow logs in the foreground
DRY_RUN=1 ./start.sh --context 65536        # print the Docker command only
```

## API access

For the default `HOST=0.0.0.0` a key is mandatory. If `TENSORFOLD_API_KEY` is empty, the
first real `./start.sh` generates a random key (Python `secrets`) and stores it in
`API_KEY_FILE` with mode `600`; the script never prints it. You can instead set a strong key
directly in `model-config.env` or the environment.

Clients send the key as a bearer token:

```bash
curl -s http://127.0.0.1:18300/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer <your-api-key>' \
  -d '{
    "model": "qwen4-35b-fp8-cyber",
    "messages": [{"role": "user", "content": "Write a Python fibonacci function."}],
    "max_tokens": 512,
    "temperature": 1.0,
    "top_p": 1.0
  }'
```

For an OpenAI client use `base_url=http://<spark-address>:18300/v1`, model id
`qwen4-35b-fp8-cyber`, and the same bearer key. For local-only access set `HOST=127.0.0.1`
in `model-config.env` and restart.

### Docker preparation separately

```bash
scripts/prepare.sh                 # build image and download weights
scripts/prepare.sh --image-only    # build only
scripts/prepare.sh --download-only # download only
scripts/prepare.sh --rebuild       # force an image rebuild
scripts/prepare.sh --cache-dir /path/to/cache   # use a non-default HF cache
```

The default build fetches [TensorFold at 3d0b1b5](https://github.com/ashhart/TensorFold/tree/3d0b1b5043a04b595c9ec5241af0f731054613df)
and applies the local FlashNext patch. It uses CUDA 13.0.2, Zig 0.17.0 and
xgrammar v0.2.8. No MiaAI checkout, additional model or external drafter is
required for MTP. See [credits and provenance](CREDITS.md).

### Upgrading an existing Spark

Keep your model cache, API key and local settings. Remove explicit `TF_REF`
and `IMAGE` overrides if they select an older build. Run from the repository root.

```bash
./scripts/prepare.sh --image-only
DRY_RUN=1 ./start.sh
./start.sh restart
./scripts/check-mtp.sh | tee flashnext.jsonl
```

The restart replaces the running container. The new image and kernel cache have
separate names. The launcher mounts the checkpoint read-only as the invoking
user. FP8 KV, FP8 projections and CUDA decode graphs are on by default for MTP.
DFlash2 disables decode graphs. See [runtime settings](scripts/flashnext.sh).

For the previous upstream build, use the following command. Any other custom
TensorFold revision also selects `Dockerfile.upstream`. Keep using the same
override for later commands, or put it in `model-config.env` to persist it.

```bash
TF_REF=dcb30798b53d3b49da5f5bf829f9460ad80c9dcc ./start.sh restart
```

If no Hugging Face token is configured, `prepare.sh` warns before downloading. For faster
or less rate-limited downloads:

```bash
export HF_TOKEN=hf_your_token
# or: hf auth login
```

## Offline workflow

Use this when the target Spark has no internet access. Two steps: build one compressed
bundle on an online machine, then apply it on the offline device. The bundle contains only
the required HF `blobs`, `snapshots`, and `refs`, plus `image.tar` and `bundle.json`, using
gzip level 9 and excluding unnecessary cache metadata.

### Step 1 — Build the bundle (online machine)

```bash
scripts/prepare-offline.sh --output /path/qwen4-cyber-offline.tar.gz
```

- The HF cache defaults to `./.offline-cache` in the invocation directory (not your home
  directory). Override with `--cache-dir /path/to/cache` (alias `--model-cache`).
- By default it downloads/repairs weights and builds a missing compatible image when Docker
  is available (on Linux; on macOS via Docker Desktop).
- To reuse an existing image archive instead:

  ```bash
  scripts/prepare-offline.sh \
    --image-archive /path/existing-image.tar \
    --output /path/qwen4-cyber-offline.tar.gz
  ```

- `--skip-prepare` skips downloads/builds when the cache is already complete.

### Step 2 — Apply the bundle (offline device)

```bash
scripts/use-offline.sh --bundle /path/qwen4-cyber-offline.tar.gz

# Or only unpack, validate, and load the image:
scripts/use-offline.sh --bundle /path/qwen4-cyber-offline.tar.gz --prepare-only
```

The script safely extracts the bundle, validates every indexed shard, loads `image.tar` only
when needed, verifies image labels, and starts with `HF_HUB_OFFLINE=1 PREPARE=0`. It never
downloads weights, builds the engine, or contacts a registry. Extraction defaults to
`./.offline-bundle` in the invocation directory; reuse it for the same bundle or pass a new
`--work-dir`. The offline device needs Docker with the NVIDIA runtime and enough disk for
the extracted weights and image.

### Platform notes

- **The CUDA image is built automatically** when Docker is available. On Linux this is
  expected to work; on macOS it uses Docker Desktop. Docker Desktop caps its build VM at a
  few GiB, and the CUDA compile can run out of memory there, so `prepare.sh` serializes the
  build on macOS (`-j1`). If it still fails, raise the Docker Desktop memory limit
  (Settings → Resources), or build the image on Linux (e.g. on the Spark) and pass it with
  `--image-archive`, or supply a compatible local image.
- The shell wrappers run in Bash on macOS/Linux and in Git Bash or WSL on Windows. For
  native Windows, use Python 3 and call `scripts/offline_bundle.py create` directly; Docker
  Desktop is needed for `docker save`, or provide `--image-archive`.
- If neither the `hf` CLI nor Python `huggingface_hub` is installed, `prepare.sh` falls back
  to `scripts/hf_download.py`, which uses only the Python standard library for public
  repositories, supports resumable `.part` downloads, and writes the HF cache layout. For
  gated/private repositories install `hf` or `huggingface_hub` and set a token.
- **Progress:** downloads and bundling show an in-place bar (percentage, speed, ETA) on a
  terminal, or periodic lines when redirected to a log. Pass `--quiet` to
  `scripts/hf_download.py` or `scripts/offline_bundle.py create` to suppress it. Ctrl+C is
  safe; rerun to resume from `.part` files.

## Benchmarking

Run on the target Spark after starting the server; no arguments are required:

```bash
python3 tools/benchmark.py
```

Defaults: **prose and Python** decode workloads at concurrency **1, 2, 3, 4**, then prefill
at **4K, 8K, 16K, 32K, 64K, 128K**. Decode uses **3 repetitions** (median); prefill uses
**1 repetition**. Sampling is temperature **1**, thinking **on**, **top_k 20**. Headings
identify backend, MTP state, and workload:

```text
Decode (Qwen4-35B-A3B FP8 Cyber · tensorfold MTP on, Prose · temp 1 · thinking on · top_k 20)
Decode (Qwen4-35B-A3B FP8 Cyber · tensorfold MTP on, Python · temp 1 · thinking on · top_k 20)
```

- `--mtp on|off|both` selects TensorFold modes (the server must have MTP for `on`).
- `--workloads prose python` selects decode workloads (default both). The Python workload is
  a substantial TTL-cache implementation task with tests, typing, persistence, concurrency,
  and enough detail to generate a long completion.
- Prefill runs once per engine/MTP configuration, never once per decode workload.
- Default prefill contexts never exceed 128K; larger values require explicit `--contexts`,
  e.g. `--contexts 262144`.

### Parallel preflight check

Before benchmarking, the script reads the effective `--parallel` from the `qwen4-cyber-tf`
container (falling back to `PARALLEL` in `model-config.env`/`MODEL_CONFIG`). By default it
requires that value to equal the **largest requested concurrency**. For the ×1–×4 report, set
`PARALLEL=4` and restart first; lower levels are valid subsets.

```bash
python3 tools/benchmark.py --concurrency 1 2 3 4   # fail clearly if unsuitable
python3 tools/benchmark.py --allow-larger-parallel  # permit a larger pool
python3 tools/benchmark.py --skip-parallel-check    # skip for a remote server
```

### Optional vLLM comparison

Provide working vLLM endpoints to add a baseline to the same Markdown report. Use separate
endpoints because vLLM MTP is configured server-side, not via the TensorFold request field:

```bash
python3 tools/benchmark.py \
  --url http://127.0.0.1:18300 \
  --model qwen4-35b-fp8-cyber \
  --api-key '<tensorfold-api-key>' \
  --vllm-url 'http://<vllm-mtp-on-address>:8000' \
  --vllm-no-mtp-url 'http://<vllm-mtp-off-address>:8000' \
  --vllm-model qwen4-35b-fp8-cyber \
  --runs 3
```

`--vllm-url` must be a working vLLM server **with MTP enabled**; `--vllm-no-mtp-url` **with
MTP disabled**. Use `--vllm-api-key` if required. The script does not start or verify vLLM;
both endpoints must already run the same model with comparable settings. No vLLM installation
is verified in this development environment.

Output is Markdown with columns **Concurrency, Aggregate tok/s, Per-stream tok/s, TTFT** for
decode and **Context, Prefill tok/s, TTFT, Prompt tokens** for prefill. Decode results appear
in separate Prose and Python tables per engine/MTP configuration. Paste new tables under
[Measured results](#measured-results).

Useful options:

```bash
python3 tools/benchmark.py                                        # defaults
python3 tools/benchmark.py --skip-prefill --concurrency 1 2 4     # quick decode-only
python3 tools/benchmark.py --workloads python --skip-prefill      # Python-only decode
python3 tools/benchmark.py --skip-decode --contexts 4096 8192 16384 --prefill-runs 1
python3 tools/benchmark.py --skip-decode --contexts 262144        # explicit large context
python3 tools/benchmark.py --label 'My model' --top-k 20 --no-thinking
```

`--container` changes the container inspected for the preflight check. `--runs N` sets decode
repetitions (default 3, median). `--prefill-runs N` sets prefill repetitions (default 1,
median). `--timeout` sets the per-request timeout. The full default prefill sweep is slow on a
1M-context model; start with a smaller `--contexts` list. If the API key was auto-generated,
pass it with `--api-key` or export `TENSORFOLD_API_KEY` first.

## Measured results

The original single-Spark trial of the FlashNext settings used the Sharpe FP8
checkpoint and the source revision credited below. These medians are from
three non-streaming requests per mode and task with one stream, 256 output
tokens, temperature 0.7, top-k 20 and high reasoning effort.

| Task | MTP off, end-to-end tok/s | MTP on, end-to-end tok/s | MTP on, server decode tok/s | Median draft acceptance |
|---|---:|---:|---:|---:|
| Prose | 50.65 | 82.24 | 84.05 | 54.1% |
| Python | 49.79 | 100.13 | 106.08 | 68.8% |

These figures predate the local patch packaging. Recheck your own build with
`./scripts/check-mtp.sh`. The diagnostic uses the prompts in
`tools/benchmark.py`, reports server counters, and compares first and repeated
prompts. The separate streaming benchmark below uses a different timer.
Its prefill labels count generated words. Check actual prompt tokens and cache
reuse before comparing prefill speeds.

```bash
python3 tools/benchmark.py --concurrency 1 --skip-prefill --temperature 0.7
```

### Streaming sweep — full defaults

Full streaming run of `tools/benchmark.py` on the target Spark with the default
serving settings: decode at concurrency ×1–×4 on the Prose and Python workloads
(median of 3 runs each), plus a single-run prefill sweep at 4K–128K. Temperature 1,
thinking on, top_k 20.

#### Decode (Qwen4-35B-A3B FP8 Cyber · tensorfold MTP on, Prose · temp 1 · thinking on · top_k 20)

| Concurrency | Aggregate tok/s | Per-stream tok/s | TTFT |
|---:|---:|---:|---:|
| ×1 | 80.7 | 80.7 | 34 ms |
| ×2 | 122.5 | 61.2 | 51 ms |
| ×3 | 153.8 | 51.3 | 68 ms |
| ×4 | 163.3 | 40.8 | 86 ms |

#### Decode (Qwen4-35B-A3B FP8 Cyber · tensorfold MTP on, Python · temp 1 · thinking on · top_k 20)

| Concurrency | Aggregate tok/s | Per-stream tok/s | TTFT |
|---:|---:|---:|---:|
| ×1 | 101.8 | 101.8 | 35 ms |
| ×2 | 127.5 | 63.8 | 51 ms |
| ×3 | 166.5 | 55.5 | 69 ms |
| ×4 | 185.7 | 46.4 | 86 ms |

#### Prefill (Qwen4-35B-A3B FP8 Cyber · tensorfold MTP on)

| Context | Prefill tok/s | TTFT | Prompt tokens |
|---:|---:|---:|---:|
| 4K | 5,150.3 | 3.77 s | 19,397 |
| 8K | 7,799.4 | 5.11 s | 39,877 |
| 16K | 8,560.1 | 10.19 s | 87,221 |
| 32K | 8,734.9 | 21.24 s | 185,525 |
| 64K | 8,343.6 | 45.80 s | 382,133 |
| 128K | 709,069.4 | 0.18 s | 131,072 |

#### Decode (Qwen4-35B-A3B FP8 Cyber · tensorfold MTP off, Prose · temp 1 · thinking on · top_k 20)

| Concurrency | Aggregate tok/s | Per-stream tok/s | TTFT |
|---:|---:|---:|---:|
| ×1 | 50.2 | 50.2 | 30 ms |
| ×2 | 79.5 | 39.7 | 44 ms |
| ×3 | 101.9 | 34.0 | 59 ms |
| ×4 | 121.6 | 30.4 | 73 ms |

#### Decode (Qwen4-35B-A3B FP8 Cyber · tensorfold MTP off, Python · temp 1 · thinking on · top_k 20)

| Concurrency | Aggregate tok/s | Per-stream tok/s | TTFT |
|---:|---:|---:|---:|
| ×1 | 50.7 | 50.7 | 30 ms |
| ×2 | 80.4 | 40.2 | 44 ms |
| ×3 | 103.0 | 34.3 | 59 ms |
| ×4 | 121.4 | 30.3 | 74 ms |

#### Prefill (Qwen4-35B-A3B FP8 Cyber · tensorfold MTP off)

| Context | Prefill tok/s | TTFT | Prompt tokens |
|---:|---:|---:|---:|
| 4K | 378,191.0 | 0.05 s | 19,397 |
| 8K | 583,245.8 | 0.07 s | 39,877 |
| 16K | 830,105.3 | 0.11 s | 87,221 |
| 32K | 1,004,270.2 | 0.18 s | 185,525 |
| 64K | 1,124,041.8 | 0.34 s | 382,133 |
| 128K | 5,665,280.1 | 0.02 s | 131,072 |

Measured with `tools/benchmark.py`. Aggregate is total completion tokens divided by wall
time; per-stream is aggregate divided by concurrency; TTFT is the mean time to the first
streamed content/reasoning token. Prefill tok/s is prompt tokens divided by TTFT. Results
use the median of `--runs`; prefill results use the median of `--prefill-runs`. If usage
is omitted by a compatible server, whitespace token count is a fallback. TensorFold MTP
state is selected per request; vLLM MTP state must be configured on its endpoint. Note
the prompt-cache effect in the prefill tables: prompt tokens run well above the context
label and TTFTs drop to milliseconds, so those tok/s figures measure cache-warmed repeats
— check actual prompt tokens and cache reuse (see above) before comparing them.

## Validation

Offline checks need no Docker, GPU, or model downloads:

```bash
python3 -m unittest discover -s tests -v
```

Against a running server (add `--api-key <your-api-key>` when required):

```bash
python3 tools/smoke.py --url http://127.0.0.1:18300
python3 tools/check.py --url http://127.0.0.1:18300 \
  --model qwen4-35b-fp8-cyber --drafted
```

`tools/check.py --drafted` compares greedy output with drafting enabled against
`draft: false`. It is a functional check, not a benchmark or a guarantee of bit-exact output
for every sampling configuration.

**Validation status:** the offline test suite and dry-run checks pass in the development
environment. This development environment has no Docker or NVIDIA GPU, so no build,
download, or serving run is claimed here; the Measured results section is filled in after
a target run.

## Troubleshooting

```bash
docker logs -f qwen4-cyber-tf
./status.sh
./stop.sh
```

- **Build or download fails:** check network access, the pinned revisions, and free disk.
- **Interrupted download:** run `scripts/prepare.sh` again. It validates every indexed shard,
  resumes missing files, and forces a fresh download only if normal repair is insufficient.
  If `HF_HUB_OFFLINE=1`, set it to `0` first so repair can reach the network.
- **Server exits during loading:** inspect the last 40 log lines and available memory.
- **Port already in use:** choose another `PORT` or stop the other service.
- **API authentication fails:** check `TENSORFOLD_API_KEY` and the generated `API_KEY_FILE`.
- **DFlash2 is slow or fails:** it is experimental and was trained on the base
  non-abliterated model; use `DRAFTS=mtp` or `DRAFTS=0` while diagnosing.

## Versioning

This recipe follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Notable changes
are recorded in [`CHANGELOG.md`](CHANGELOG.md) using the
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format, and each release is tagged
`vX.Y.Z` in git.

## Licenses

Sharpe-LAI's original recipe code is MIT-licensed. The adapted Dockerfile,
FlashNext runtime settings and patch are covered by [Apache-2.0](licenses/miaai/LICENSE)
and the applicable [third-party notices](licenses/tensorfold/THIRD_PARTY_NOTICES.md).
The default image includes these files under `/opt/tensorfold/share/doc/`. The NVIDIA base image and
its software remain under NVIDIA's terms.

The model checkpoint (`sharpe-nl/Qwen4-35B-A3B-FP8-Cyber`, its BF16 base
`sharpe-nl/Qwen4-35B-A3B-Cyber`, and `Qwen/Qwen4-35B-A3B`) and the optional DFlash2
drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`) are **Apache-2.0**. See `NOTICE` and
`CREDITS.md` for source links.
