#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${SCRIPT_DIR}/../.env"
if [[ -f "$ENV_FILE" ]]; then
  while IFS='=' read -r key val; do
    key="${key#"${key%%[![:space:]]*}"}"
    key="${key%"${key##*[![:space:]]}"}"
    [[ -z "$key" || "$key" == \#* ]] && continue
    val="${val%$'\r'}"
    val="${val#\"}" ; val="${val%\"}"
    val="${val#\'}" ; val="${val%\'}"
    if [[ -z "${!key:-}" ]]; then
      export "$key=$val"
    fi
  done < "$ENV_FILE"
fi

URL="${DEPLOY_WEBHOOK_URL:-http://localhost:8005}"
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
