#!/usr/bin/env bash
# Run on an online machine to create one compressed offline bundle.
# macOS/Linux: Bash. Windows: Git Bash or WSL; native Windows can call
# scripts/offline_bundle.py create directly with Python 3.
set -euo pipefail
INVOCATION_DIR="$PWD"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
source ./scripts/config.sh

usage() {
  cat <<'EOF'
Usage: scripts/prepare-offline.sh [--output FILE.tar.gz] [--image-archive FILE.tar] [--skip-prepare]

  --output FILE       Output bundle path (default: ./qwen4-cyber-offline.tar.gz).
  --image-archive     Use an existing docker save archive instead of docker save.
  --cache-dir PATH    Use a non-default HF cache directory (alias: --model-cache).
  --skip-prepare      Do not download weights or build a missing image.
  -h, --help          Show this help.

The bundle contains the required HF cache directories, image.tar, and bundle.json.
On Linux the image is built automatically. On macOS the image is built with Docker
Desktop; if that build fails, build it on Linux or provide --image-archive. Native
Windows users can invoke offline_bundle.py with Python 3 directly.
EOF
}

OUTPUT="$INVOCATION_DIR/qwen4-cyber-offline.tar.gz"
CACHE_DIR="$INVOCATION_DIR/.offline-cache"
IMAGE_ARCHIVE=""
SKIP_PREPARE=0
while (($#)); do
  case "$1" in
    --output)
      (($# >= 2)) || die "--output requires a path"
      OUTPUT=$2
      shift 2
      ;;
    --image-archive)
      (($# >= 2)) || die "--image-archive requires a path"
      IMAGE_ARCHIVE=$2
      shift 2
      ;;
    --cache-dir|--model-cache)
      (($# >= 2)) || die "--cache-dir requires a path"
      CACHE_DIR=$2
      shift 2
      ;;
    --skip-prepare)
      SKIP_PREPARE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown option: $1"
      ;;
  esac
done

if [[ "$OUTPUT" != /* ]]; then
  OUTPUT="$INVOCATION_DIR/$OUTPUT"
fi
if [[ "$CACHE_DIR" != /* ]]; then
  CACHE_DIR="$INVOCATION_DIR/$CACHE_DIR"
fi
mkdir -p "$CACHE_DIR"
HF_CACHE="$(cd "$CACHE_DIR" && pwd)"
export HF_CACHE
command -v python3 >/dev/null 2>&1 || die "Python 3 is required"

if (( ! SKIP_PREPARE )); then
  prepare_rc=0
  ./scripts/prepare.sh --download-only || prepare_rc=$?
  if (( prepare_rc == 130 )); then
    die "Model download interrupted; rerun to resume from .part files"
  fi
  if (( prepare_rc != 0 )); then
    die "Model preparation failed; see messages above"
  fi
fi

image_ready() {
  command -v docker >/dev/null 2>&1 || return 1
  local ref sm
  ref=$(docker image inspect -f '{{index .Config.Labels "tf.ref"}}' "$IMAGE" 2>/dev/null || true)
  sm=$(docker image inspect -f '{{index .Config.Labels "tf.sm"}}' "$IMAGE" 2>/dev/null || true)
  [[ "$ref" == "$TF_REF" && "$sm" == "$TF_SM" ]]
}

if [[ -z "$IMAGE_ARCHIVE" ]] && ! image_ready; then
  if [[ "$SKIP_PREPARE" != "0" ]]; then
    die "No compatible local Docker image. Build the image or provide --image-archive"
  fi
  command -v docker >/dev/null 2>&1 || die "Docker is required to build the image; install Docker or provide --image-archive"
  # Build on any platform with Docker. This is expected to work on Linux; on
  # macOS it uses Docker Desktop, whose build VM is memory-capped and can run
  # out of memory during the CUDA compile. prepare.sh serializes that build on
  # macOS; if it still fails, raise the Docker Desktop memory limit or build on
  # Linux / provide --image-archive.
  if ! ./scripts/prepare.sh --image-only; then
    die "Could not build the image on $(uname -s 2>/dev/null || echo this platform). On macOS, raise the Docker Desktop memory limit (Settings > Resources); otherwise build it on Linux or provide --image-archive"
  fi
fi
if [[ -n "$IMAGE_ARCHIVE" && ! -f "$IMAGE_ARCHIVE" ]]; then
  die "Image archive does not exist: $IMAGE_ARCHIVE"
fi

bundle_args=(
  create
  --hf-cache "$HF_CACHE"
  --model-id "$MODEL_ID"
  --model-revision "$MODEL_REVISION"
  --drafter-id "$DRAFTER_ID"
  --drafter-revision "$DRAFTER_REVISION"
  --drafts "$DRAFTS"
  --image "$IMAGE"
  --tf-ref "$TF_REF"
  --tf-sm "$TF_SM"
  --output "$OUTPUT"
)
if [[ -n "$IMAGE_ARCHIVE" ]]; then
  bundle_args+=(--image-archive "$IMAGE_ARCHIVE")
fi
python3 "$REPO_ROOT/scripts/offline_bundle.py" "${bundle_args[@]}"
