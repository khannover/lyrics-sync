#!/usr/bin/env bash
set -euo pipefail

URL="${DEPLOY_WEBHOOK_URL:-https://lyricsync.bancamp.de}"
SECRET="${DEPLOY_WEBHOOK_SECRET:-}"
BASE="${URL%/}"

if [[ -z "$SECRET" ]]; then
  echo "Error: DEPLOY_WEBHOOK_SECRET is not set." >&2
  exit 1
fi

if [[ "${1:-}" == "--status" ]]; then
  curl -fsS -H "X-Deploy-Token: ${SECRET}" "${BASE}/_deploy/status"
  echo
  exit 0
fi

TS="$(date +%s)"
BODY='{"trigger":"manual"}'
SIG="sha256=$(printf '%s.%s' "$TS" "$BODY" | openssl dgst -sha256 -hmac "$SECRET" | awk '{print $2}')"

curl -fsS -X POST "${BASE}/_deploy" \
  -H "Content-Type: application/json" \
  -H "X-Deploy-Timestamp: ${TS}" \
  -H "X-Deploy-Signature: ${SIG}" \
  -d "$BODY"
echo
