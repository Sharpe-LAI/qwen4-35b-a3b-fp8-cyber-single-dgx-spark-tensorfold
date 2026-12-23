#!/usr/bin/env bash
# Show container and HTTP status without changing anything.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh

if ! command -v docker >/dev/null 2>&1; then
  die "Docker is not installed"
fi
if docker inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
  docker inspect -f 'Container: {{.Name}}\nState: {{.State.Status}}\nRunning: {{.State.Running}}\nExit code: {{.State.ExitCode}}' "$CONTAINER_NAME"
else
  log "Container $CONTAINER_NAME does not exist"
fi

api_host="$HOST"
[[ "$api_host" == "0.0.0.0" || "$api_host" == "::" ]] && api_host=127.0.0.1
[[ "$api_host" == *:* ]] && api_host="[$api_host]"
url="http://$api_host:$PORT"
auth=()
_api_key="${TENSORFOLD_API_KEY:-}"
if [[ -z "$_api_key" && -s "$API_KEY_FILE" ]]; then
  IFS= read -r _api_key < "$API_KEY_FILE" || true
fi
if [[ -n "$_api_key" ]]; then
  auth=(-H "Authorization: Bearer $_api_key")
fi
if command -v curl >/dev/null 2>&1 && curl -sf --max-time 5 "${auth[@]}" "$url/health" >/dev/null 2>&1; then
  log "HTTP health: OK ($url/health)"
  curl -sf --max-time 5 "${auth[@]}" "$url/v1/models" | python3 -c 'import json,sys; d=json.load(sys.stdin); print("Models:", ", ".join(m["id"] for m in d.get("data", [])))' || true
else
  log "HTTP health: not ready ($url/health)"
fi
