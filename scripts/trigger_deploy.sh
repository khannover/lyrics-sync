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

SECRET="${DEPLOY_WEBHOOK_SECRET:-}"
if [[ -z "$SECRET" ]]; then
  echo "Error: DEPLOY_WEBHOOK_SECRET is not set." >&2
  exit 1
fi

RAW_URLS="${DEPLOY_WEBHOOK_URLS:-${DEPLOY_WEBHOOK_URL:-http://localhost:8005}}"
IFS=',' read -r -a TARGETS <<< "$RAW_URLS"

FAILED=0
for raw_target in "${TARGETS[@]}"; do
  base="${raw_target#"${raw_target%%[![:space:]]*}"}"
  base="${base%"${base##*[![:space:]]}"}"
  base="${base%/}"
  [[ -z "$base" ]] && continue

  if [[ "${#TARGETS[@]}" -gt 1 ]]; then
    echo "=== ${base} ==="
  fi

  if [[ "${1:-}" == "--status" ]]; then
    if ! curl -fsS -H "X-Deploy-Token: ${SECRET}" "${base}/_deploy/status"; then
      FAILED=$((FAILED + 1))
    fi
    echo
    continue
  fi

  TS="$(date +%s)"
  BODY='{"trigger":"manual"}'
  SIG="sha256=$(printf '%s.%s' "$TS" "$BODY" | openssl dgst -sha256 -hmac "$SECRET" | awk '{print $2}')"

  if ! curl -fsS -X POST "${base}/_deploy" \
    -H "Content-Type: application/json" \
    -H "X-Deploy-Timestamp: ${TS}" \
    -H "X-Deploy-Signature: ${SIG}" \
    -d "$BODY"; then
    FAILED=$((FAILED + 1))
  fi
  echo
done

exit "$FAILED"
