#!/usr/bin/env bash
# Delete the paid RouteGuard resources after a test window (proposal section 10: endpoints exist
# only while testing). Keeps the resource group and the PiCar OS AI services account / picar-vla
# deployment, which PiCar OS itself uses. Run by a team member; check the portal afterwards.
#
#   APP=<gateway app name> ./teardown.sh              # gateway only
#   APP=<name> AML_WORKSPACE=<ws> ./teardown.sh       # gateway + fusion endpoint
set -euo pipefail

RG="${RG:-rg-picar-os}"
PLAN="${PLAN:-plan-routeguard-gw}"
ENDPOINT="${AML_ENDPOINT:-routeguard-fusion}"

if [ -n "${APP:-}" ]; then
  az webapp delete -g "$RG" -n "$APP" || true
fi
az appservice plan delete -g "$RG" -n "$PLAN" --yes || true      # the plan is what is billed
if [ -n "${AML_WORKSPACE:-}" ]; then
  az ml online-endpoint delete -g "$RG" -w "$AML_WORKSPACE" -n "$ENDPOINT" --yes || true
fi
echo "Remaining resources in $RG:"
az resource list -g "$RG" --query "[].{name:name,type:type}" -o table
