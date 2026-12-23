#!/usr/bin/env bash
# Stop and remove the container started by start.sh. Safe to run more than once.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh

command -v docker >/dev/null 2>&1 || die "Docker is not installed"
if ! docker inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
  log "No container named $CONTAINER_NAME; nothing to stop"
  exit 0
fi

if [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME")" == "true" ]]; then
  log "Stopping $CONTAINER_NAME (up to ${STOP_TIMEOUT}s)"
  docker stop -t "$STOP_TIMEOUT" "$CONTAINER_NAME" >/dev/null
fi
docker rm -f "$CONTAINER_NAME" >/dev/null
log "Stopped and removed $CONTAINER_NAME; GPU memory is released"
