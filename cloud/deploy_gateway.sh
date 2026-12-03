#!/usr/bin/env bash
# Deploy the RouteGuard decision gateway to Azure App Service (proposal section 10).
#
# COSTS MONEY: an App Service B1 Linux plan is billed per hour while it exists (check the current
# price in the Azure pricing calculator for francecentral). Run this only for a test window, by a
# team member, and run ./teardown.sh afterwards. Nothing in the repo runs it automatically.
#
# Prerequisites: az CLI logged in (az login), subscription "Azure for Students" selected,
# python3 on PATH (used to build the zip). Region policy allows francecentral only for this group.
#
# Secrets are never written to the repo. Provide them as env vars when you run this script:
#   GATEWAY_DEVICE_TOKENS_SHA256   comma-separated sha256 hex of device tokens (see README "Device tokens")
#   AZURE_OPENAI_KEY               optional; fetched from the AI services account if unset
#   AZUREML_ENDPOINT_URL, AZUREML_ENDPOINT_KEY   optional; mode C (see fusion/deploy_endpoint.sh)
#
# Budget alert: set one once in the portal (Cost Management -> Budgets -> scope rg-picar-os, e.g.
# 10 EUR/month with an e-mail alert at 50 % and 90 %). Student subscriptions often reject
# `az consumption budget create`, so the portal is the reliable path.
set -euo pipefail

RG="${RG:-rg-picar-os}"
LOCATION="${LOCATION:-francecentral}"
PLAN="${PLAN:-plan-routeguard-gw}"
APP="${APP:-routeguard-gw-$RANDOM}"      # must be globally unique; pass APP=... to reuse a name
AI_ACCOUNT="${AI_ACCOUNT:-picar-os-ai-042c}"
DEPLOYMENT="${AZURE_OPENAI_DEPLOYMENT:-picar-vla}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"

: "${GATEWAY_DEVICE_TOKENS_SHA256:?set GATEWAY_DEVICE_TOKENS_SHA256 (see cloud/README.md)}"
if [ -z "${AZURE_OPENAI_KEY:-}" ]; then
  AZURE_OPENAI_KEY="$(az cognitiveservices account keys list -g "$RG" -n "$AI_ACCOUNT" --query key1 -o tsv)"
fi
OPENAI_ENDPOINT="https://${AI_ACCOUNT}.openai.azure.com"

# Package: gateway + the shared contract (as picar_os.routeguard.contract, without the rest of PiCar OS).
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/picar_os/routeguard"
cp "$HERE/gateway/app.py" "$HERE/gateway/requirements.txt" "$STAGE/"
cp "$ROOT/picar_os/routeguard/contract.py" "$STAGE/picar_os/routeguard/"
: > "$STAGE/picar_os/__init__.py"
: > "$STAGE/picar_os/routeguard/__init__.py"
(cd "$STAGE" && python3 -c "import shutil; shutil.make_archive('gateway', 'zip', '.')")

az appservice plan create -g "$RG" -n "$PLAN" -l "$LOCATION" --sku B1 --is-linux -o none
az webapp create -g "$RG" -p "$PLAN" -n "$APP" --runtime "PYTHON:3.11" -o none
az webapp update -g "$RG" -n "$APP" --https-only true -o none
az webapp config set -g "$RG" -n "$APP" --ftps-state Disabled --min-tls-version 1.2 \
  --startup-file "gunicorn -w 2 -k uvicorn.workers.UvicornWorker --timeout 30 --bind 0.0.0.0:8000 app:app" -o none
az webapp config appsettings set -g "$RG" -n "$APP" -o none --settings \
  SCM_DO_BUILD_DURING_DEPLOYMENT=true \
  GATEWAY_DEVICE_TOKENS_SHA256="$GATEWAY_DEVICE_TOKENS_SHA256" \
  AZURE_OPENAI_ENDPOINT="$OPENAI_ENDPOINT" \
  AZURE_OPENAI_DEPLOYMENT="$DEPLOYMENT" \
  AZURE_OPENAI_KEY="$AZURE_OPENAI_KEY" \
  AZUREML_ENDPOINT_URL="${AZUREML_ENDPOINT_URL:-}" \
  AZUREML_ENDPOINT_KEY="${AZUREML_ENDPOINT_KEY:-}" \
  GATEWAY_PROVIDER_TIMEOUT_S="${GATEWAY_PROVIDER_TIMEOUT_S:-2.5}"
az webapp deploy -g "$RG" -n "$APP" --src-path "$STAGE/gateway.zip" --type zip -o none

echo "Gateway: https://${APP}.azurewebsites.net  (health: /healthz, decisions: POST /v1/decision)"
echo "Set this URL as the car's RouteGuard gateway URL. Tear down with: APP=$APP ./teardown.sh"
