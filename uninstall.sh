#!/usr/bin/env bash
# Safely remove the Qwen4-35B-A3B FP8 Cyber recipe resources owned by this repository.
# Only resources this recipe created are removed; other Hugging Face models that
# share the same cache are never touched.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
source ./scripts/config.sh

usage() {
  cat <<'EOF'
Usage: ./uninstall.sh [options]

Removes the Qwen4-35B-A3B FP8 Cyber container, Docker image, model weights, and state.
Only resources owned by this recipe are removed. Other Hugging Face models in
the same cache are never touched.

Options:
  --keep-weights   Keep the downloaded model weights.
  --keep-image     Keep the Docker image.
  --dry-run        Show what would be removed without removing anything.
  --yes, -y        Do not ask for confirmation.
  -h, --help       Show this help.
EOF
}

KEEP_WEIGHTS=0
KEEP_IMAGE=0
DRY_RUN=0
ASSUME_YES=0
while (($#)); do
  case "$1" in
    --keep-weights) KEEP_WEIGHTS=1 ;;
    --keep-image) KEEP_IMAGE=1 ;;
    --dry-run) DRY_RUN=1 ;;
    --yes|-y) ASSUME_YES=1 ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
  shift
done

# Collect the resources this recipe owns. Each entry is checked for existence so
# the script never attempts to remove something that is not there.
targets=()

if docker inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
  targets+=("docker container: $CONTAINER_NAME")
fi

if (( ! KEEP_IMAGE )) && docker image inspect "$IMAGE" >/dev/null 2>&1; then
  targets+=("docker image: $IMAGE")
fi

if (( ! KEEP_WEIGHTS )); then
  model_repo="$(repo_cache_dir "$MODEL_ID")"
  if [[ -d "$model_repo" ]]; then
    targets+=("model weights: $model_repo")
  fi
  if [[ "$DRAFTS" == "dflash2" ]]; then
    drafter_repo="$(repo_cache_dir "$DRAFTER_ID")"
    if [[ -d "$drafter_repo" ]]; then
      targets+=("drafter weights: $drafter_repo")
    fi
  fi
fi

if [[ -d "$STATE_DIR" ]]; then
  targets+=("state directory: $STATE_DIR")
fi
if [[ -d "$LOG_DIR" ]]; then
  targets+=("log directory: $LOG_DIR")
fi

if (( ${#targets[@]} == 0 )); then
  log "Nothing to remove; this recipe does not appear to be installed."
  exit 0
fi

if (( DRY_RUN )); then
  log "Dry run: would remove the following:"
  for target in "${targets[@]}"; do
    printf '  - %s\n' "$target"
  done
  exit 0
fi

log "The following will be removed:"
for target in "${targets[@]}"; do
  printf '  - %s\n' "$target"
done
printf '\n'

if (( ! ASSUME_YES )); then
  if [[ ! -t 0 ]]; then
    die "Refusing to delete without confirmation; rerun with --yes for non-interactive use, or --dry-run to preview."
  fi
  printf 'Continue? [y/N] '
  read -r reply
  if [[ "$reply" != "y" && "$reply" != "Y" ]]; then
    log "Aborted; nothing was removed."
    exit 0
  fi
fi

if docker inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
  if docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1; then
    log "Removed container $CONTAINER_NAME"
  else
    warn "Could not remove container $CONTAINER_NAME"
  fi
fi

if (( ! KEEP_IMAGE )) && docker image inspect "$IMAGE" >/dev/null 2>&1; then
  if docker rmi "$IMAGE" >/dev/null 2>&1; then
    log "Removed image $IMAGE"
  else
    warn "Could not remove image $IMAGE (it may be used by another container); leaving it in place."
  fi
fi

if (( ! KEEP_WEIGHTS )); then
  model_repo="$(repo_cache_dir "$MODEL_ID")"
  if [[ -d "$model_repo" ]]; then
    if rm -rf "$model_repo"; then
      log "Removed model weights $model_repo"
    else
      warn "Could not remove model weights $model_repo"
    fi
  fi
  if [[ "$DRAFTS" == "dflash2" ]]; then
    drafter_repo="$(repo_cache_dir "$DRAFTER_ID")"
    if [[ -d "$drafter_repo" ]]; then
      if rm -rf "$drafter_repo"; then
        log "Removed drafter weights $drafter_repo"
      else
        warn "Could not remove drafter weights $drafter_repo"
      fi
    fi
  fi
fi

if [[ -d "$STATE_DIR" ]]; then
  if rm -rf "$STATE_DIR"; then
    log "Removed state directory $STATE_DIR"
  else
    warn "Could not remove state directory $STATE_DIR"
  fi
fi
if [[ -d "$LOG_DIR" ]]; then
  if rm -rf "$LOG_DIR"; then
    log "Removed log directory $LOG_DIR"
  else
    warn "Could not remove log directory $LOG_DIR"
  fi
fi

log "Uninstall complete."
log "Optional manual cleanup if you used the offline workflow:"
log "  - the offline bundle file (e.g. qwen4-cyber-offline.tar.gz)"
log "  - the offline extraction directory (e.g. ./.offline-bundle)"
log "  - the CUDA kernel cache at $KERNEL_CACHE (kept to speed up a future reinstall)"
