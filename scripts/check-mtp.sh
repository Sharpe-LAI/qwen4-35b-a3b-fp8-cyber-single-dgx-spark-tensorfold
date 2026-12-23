#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh
export PORT API_KEY_FILE TENSORFOLD_API_KEY
export MODEL_NAME="$SERVED_NAME"
exec python3 tools/check_mtp.py
