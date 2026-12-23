#!/usr/bin/env bash
# Use a bundle created by prepare-offline.sh on an offline Linux device.
set -euo pipefail
INVOCATION_DIR="$PWD"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

usage() {
  cat <<'EOF'
Usage: scripts/use-offline.sh --bundle FILE.tar.gz [--work-dir PATH] [--prepare-only]

  --bundle FILE       Compressed bundle created by prepare-offline.sh.
  --work-dir PATH     Persistent extraction directory (default: ./.offline-bundle in the invocation directory).
  --prepare-only      Unpack, validate, and load the image without starting the server.
  -h, --help          Show this help.

The default action starts the model with HF_HUB_OFFLINE=1 and PREPARE=0.
EOF
}

BUNDLE=""
WORK_DIR="${OFFLINE_WORK_DIR:-$INVOCATION_DIR/.offline-bundle}"
PREPARE_ONLY=0
while (($#)); do
  case "$1" in
    --bundle|-b)
      (($# >= 2)) || die "--bundle requires a path"
      BUNDLE=$2
      shift 2
      ;;
    --work-dir)
      (($# >= 2)) || die "--work-dir requires a path"
      WORK_DIR=$2
      shift 2
      ;;
    --prepare-only)
      PREPARE_ONLY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      if [[ -z "$BUNDLE" ]]; then
        BUNDLE=$1
        shift
      else
        die "unknown option: $1"
      fi
      ;;
  esac
done

if [[ "$WORK_DIR" != /* ]]; then
  WORK_DIR="$INVOCATION_DIR/$WORK_DIR"
fi
[[ -n "$BUNDLE" ]] || die "Provide --bundle FILE.tar.gz"
[[ -f "$BUNDLE" ]] || die "Offline bundle does not exist: $BUNDLE"
command -v python3 >/dev/null 2>&1 || die "Python 3 is required"
mkdir -p "$WORK_DIR"
if [[ ! -f "$WORK_DIR/offline.env" ]]; then
  python3 "$SCRIPT_DIR/offline_bundle.py" extract --bundle "$BUNDLE" --destination "$WORK_DIR"
else
  log "Reusing extracted offline bundle in $WORK_DIR"
fi

# The bundle metadata is authoritative for model/cache/image settings.
export MODEL_CONFIG="$WORK_DIR/offline.env"
unset HF_CACHE MODEL_ID MODEL_REVISION DRAFTER_ID DRAFTER_REVISION DRAFTS IMAGE TF_REF TF_SM
source ./scripts/config.sh
export HF_HUB_OFFLINE=1

model_sub=$(model_snapshot)
python3 "$SCRIPT_DIR/validate_checkpoint.py" "$model_sub" qwen4
[[ "$DRAFTS" != "dflash2" ]] || python3 "$SCRIPT_DIR/validate_checkpoint.py" "$(drafter_snapshot)" drafter

command -v docker >/dev/null 2>&1 || die "Docker is required to use the offline image"
image_matches() {
  local ref sm
  ref=$(docker image inspect -f '{{index .Config.Labels "tf.ref"}}' "$IMAGE" 2>/dev/null || true)
  sm=$(docker image inspect -f '{{index .Config.Labels "tf.sm"}}' "$IMAGE" 2>/dev/null || true)
  [[ "$ref" == "$TF_REF" && "$sm" == "$TF_SM" ]]
}
if ! image_matches; then
  [[ -f "$WORK_DIR/image.tar" ]] || die "Bundle has no image.tar: $WORK_DIR/image.tar"
  log "Loading offline image from $WORK_DIR/image.tar"
  docker load -i "$WORK_DIR/image.tar"
fi
image_matches || die "Offline image does not match the bundle metadata"
log "Offline model and image are ready"

if (( PREPARE_ONLY )); then
  log "Prepare-only mode: server was not started"
  exit 0
fi
HF_HUB_OFFLINE=1 PREPARE=0 ./start.sh
