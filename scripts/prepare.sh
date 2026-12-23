#!/usr/bin/env bash
# Build the TensorFold image and download/repair official checkpoints.
# A snapshot is considered complete only after all indexed files validate.
set -euo pipefail
INVOCATION_DIR="$PWD"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
source ./scripts/config.sh

usage() {
  cat <<'EOF'
Usage: scripts/prepare.sh [--rebuild] [--image-only] [--download-only]

  --cache-dir PATH   Use a different Hugging Face cache directory.
  --rebuild        Rebuild the Docker image without using the build cache.
  --image-only     Build the image but do not download model weights.
  --download-only  Download or repair weights but do not build the image.
  -h, --help       Show this help.
EOF
}

REBUILD=0
DO_IMAGE=1
DO_DOWNLOAD=1
CACHE_OVERRIDE=""
while (($#)); do
  case "$1" in
    --cache-dir|--model-cache)
      (($# >= 2)) || die "--cache-dir requires a path"
      CACHE_OVERRIDE=$2
      shift
      ;;
    --rebuild) REBUILD=1 ;;
    --image-only) DO_DOWNLOAD=0 ;;
    --download-only) DO_IMAGE=0 ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
  shift
done

if [[ -n "$CACHE_OVERRIDE" ]]; then
  if [[ "$CACHE_OVERRIDE" != /* ]]; then
    CACHE_OVERRIDE="$INVOCATION_DIR/$CACHE_OVERRIDE"
  fi
  mkdir -p "$CACHE_OVERRIDE"
  HF_CACHE="$(cd "$CACHE_OVERRIDE" && pwd)"
  export HF_CACHE
fi
[[ "$HF_CACHE" = /* && "$KERNEL_CACHE" = /* ]] || die "HF_CACHE and KERNEL_CACHE must be absolute paths"
if (( DO_DOWNLOAD )) && ! command -v python3 >/dev/null 2>&1; then
  die "Python 3 is required to validate checkpoint snapshots"
fi
mkdir -p "$HF_CACHE" "$KERNEL_CACHE" "$STATE_DIR" "$LOG_DIR"

free_gb() {
  python3 - "$1" <<'PY'
import shutil
import sys

print(int(shutil.disk_usage(sys.argv[1]).free / (1024**3)))
PY
}

build_image() {
  command -v docker >/dev/null 2>&1 || die "Docker is required to build the image"
  local have_ref have_sm
  have_ref=$(docker image inspect -f '{{index .Config.Labels "tf.ref"}}' "$IMAGE" 2>/dev/null || true)
  have_sm=$(docker image inspect -f '{{index .Config.Labels "tf.sm"}}' "$IMAGE" 2>/dev/null || true)
  if (( ! REBUILD )) && [[ "$have_ref" == "$TF_REF" && "$have_sm" == "$TF_SM" ]]; then
    log "Image $IMAGE is already built for TensorFold ${TF_REF:0:7}, SM$TF_SM"
    return
  fi
  log "Building $IMAGE (this can take a while on the first run)"
  # Docker Desktop on macOS usually caps the build VM at a few GiB; the CUDA
  # compile can exceed it and fail with "cannot allocate memory". Serialize the
  # build there to stay within the limit. On Linux, leave it unset so zig uses
  # all cores.
  local build_jobs=""
  if [[ "$(uname -s)" == "Darwin" ]]; then
    build_jobs=1
  fi
  docker build \
    --build-arg "BASE_IMAGE=$BASE_IMAGE" \
    --build-arg "TF_REPO=$TF_REPO" \
    --build-arg "TF_REF=$TF_REF" \
    --build-arg "ZIG_VERSION=$ZIG_VERSION" \
    --build-arg "ZIG_SHA256=$ZIG_SHA256" \
    --build-arg "TF_SM=$TF_SM" \
    --build-arg "TF_RELEASE_URL=$TF_RELEASE_URL" \
    --build-arg "TF_RELEASE_AARCH64_SHA256=$TF_RELEASE_AARCH64_SHA256" \
    --build-arg "TF_BUILD_JOBS=$build_jobs" \
    -t "$IMAGE" \
    "$REPO_ROOT"
  log "Built $IMAGE"
}

python_has_hub() {
  python3 -c 'import huggingface_hub' >/dev/null 2>&1
}

python_download() {
  local force=$1
  HF_REPO="$2" HF_REV="$3" HF_CACHE_DIR="$HF_CACHE/hub" HF_FORCE="$force" python3 - <<'PY'
import os
from huggingface_hub import snapshot_download

kwargs = {
    "repo_id": os.environ["HF_REPO"],
    "cache_dir": os.environ["HF_CACHE_DIR"],
}
if os.environ["HF_REV"]:
    kwargs["revision"] = os.environ["HF_REV"]
if os.environ["HF_FORCE"] == "1":
    kwargs["force_download"] = True
snapshot_download(**kwargs)
PY
}

hf_supports_force() {
  local help
  help=$(hf download --help 2>&1) || return 1
  [[ "$help" == *"--force-download"* ]]
}

download_repo() {
  local repo_id=$1 rev=$2 label=$3 force=${4:-0}
  local force_note=""
  warn_if_no_hf_token
  if (( force )); then
    force_note=" (force)"
  fi
  log "Downloading $label: $repo_id${rev:+@$rev}${force_note}"

  if command -v hf >/dev/null 2>&1; then
    if (( force )) && ! hf_supports_force; then
      if python_has_hub; then
        python_download 1 "$repo_id" "$rev"
        return
      fi
      warn "hf does not support --force-download; retrying a normal download"
      force=0
    fi
    local args=(download "$repo_id" --cache-dir "$HF_CACHE/hub")
    if [[ -n "$rev" ]]; then
      args+=(--revision "$rev")
    fi
    if (( force )); then
      args+=(--force-download)
    fi
    hf "${args[@]}"
  elif python_has_hub; then
    python_download "$force" "$repo_id" "$rev"
  else
    local args=(--repo-id "$repo_id" --cache-dir "$HF_CACHE")
    if [[ -n "$rev" ]]; then
      args+=(--revision "$rev")
    fi
    if (( force )); then
      args+=(--force)
    fi
    python3 "$REPO_ROOT/scripts/hf_download.py" "${args[@]}"
  fi
}

validate_snapshot() {
  python3 "$REPO_ROOT/scripts/validate_checkpoint.py" "$1" "$2"
}

ensure_snapshot() {
  local repo_id=$1 rev=$2 label=$3 kind=$4 sub=$5
  local output rc=0

  if [[ ! -d "$sub" ]]; then
    log "Snapshot directory does not exist yet; downloading $label"
  elif output=$(validate_snapshot "$sub" "$kind" 2>&1); then
    log "$label is complete: $sub"
    return
  else
    log "Snapshot incomplete; resuming download: $sub"
  fi

  if [[ "$HF_HUB_OFFLINE" == "1" ]]; then
    die "Cannot repair an incomplete snapshot while HF_HUB_OFFLINE=1; set HF_HUB_OFFLINE=0 and retry"
  fi
  local avail
  avail=$(free_gb "$HF_CACHE")
  if [[ -n "$avail" && "$avail" -lt "$MIN_FREE_GB" ]]; then
    die "Only $avail GB free on $HF_CACHE; at least $MIN_FREE_GB GB is recommended"
  fi

  download_repo "$repo_id" "$rev" "$label" 0 || rc=$?
  if (( rc == 130 )); then
    log "Download interrupted; rerun to resume from .part files"
    exit 130
  fi
  if (( rc != 0 )); then
    die "Download failed for $label; check the network and rerun scripts/prepare.sh"
  fi
  if output=$(validate_snapshot "$sub" "$kind" 2>&1); then
    log "$label repair complete: $sub"
    return
  fi
  printf '%s\n' "$output" >&2

  log "Normal download did not complete the snapshot; forcing a fresh download"
  download_repo "$repo_id" "$rev" "$label" 1 || rc=$?
  if (( rc == 130 )); then
    log "Forced download interrupted; rerun to resume from .part files"
    exit 130
  fi
  if (( rc != 0 )); then
    die "Forced download failed for $label"
  fi
  if output=$(validate_snapshot "$sub" "$kind" 2>&1); then
    log "$label forced repair complete: $sub"
    return
  fi
  printf '%s\n' "$output" >&2
  die "Checkpoint is still incomplete after repair: $sub"
}

if (( DO_IMAGE )); then
  build_image
fi

if (( DO_DOWNLOAD )); then
  model_sub=$(model_snapshot)
  ensure_snapshot "$MODEL_ID" "$MODEL_REVISION" "Qwen4 FP8 Cyber checkpoint" qwen4 "$model_sub"
  if [[ "$DRAFTS" == "dflash2" ]]; then
    drafter_sub=$(drafter_snapshot)
    ensure_snapshot "$DRAFTER_ID" "$DRAFTER_REVISION" "DFlash2 drafter" drafter "$drafter_sub"
  fi
fi

log "Preparation complete"
log "Model snapshot: $(model_snapshot)"
if [[ "$DRAFTS" == "dflash2" ]]; then
  log "Drafter snapshot: $(drafter_snapshot)"
fi
