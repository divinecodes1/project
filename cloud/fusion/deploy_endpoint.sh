#!/usr/bin/env bash
# Create or delete the RouteGuard fusion endpoint (mode C) on Azure ML (proposal sections 9, 10).
#
# COSTS MONEY: a managed online deployment is billed per instance-hour while it exists, even with
# no traffic. Create it only for a test window and delete it right after (proposal: "created only
# for test windows and deleted afterwards"). Run by a team member, never automatically.
#
#   ./deploy_endpoint.sh create <model_dir>    # model_dir from train.py (model.pt + meta.json)
#   ./deploy_endpoint.sh delete
#
# Needs: az CLI with the ml extension (az extension add -n ml), az login, and an Azure ML workspace.
# One-time workspace creation (also creates a storage account, key vault and app insights, which
# cost a little while they exist; delete the workspace at the end of the course):
#   az ml workspace create -g rg-picar-os -n mlw-routeguard -l francecentral
# Student subscriptions have a small vCPU quota; Azure ML also reserves ~20 % extra for upgrades.
# If creation fails with a quota error, try INSTANCE_TYPE=Standard_F2s_v2 or request more quota.
set -euo pipefail

RG="${RG:-rg-picar-os}"
WS="${AML_WORKSPACE:-mlw-routeguard}"
EP="${AML_ENDPOINT:-routeguard-fusion}"
INSTANCE_TYPE="${INSTANCE_TYPE:-Standard_DS2_v2}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
ML=(--resource-group "$RG" --workspace-name "$WS")

case "${1:-}" in
  create)
    MODEL_DIR="$(cd "${2:?usage: $0 create <model_dir>}" && pwd)"
    [ -f "$MODEL_DIR/model.pt" ] && [ -f "$MODEL_DIR/meta.json" ] || { echo "missing model.pt/meta.json in $MODEL_DIR"; exit 1; }
    STAGE="$(mktemp -d)"
    trap 'rm -rf "$STAGE"' EXIT
    mkdir -p "$STAGE/picar_os/routeguard"
    cp "$HERE/score.py" "$STAGE/"
    cp "$ROOT/picar_os/routeguard/contract.py" "$STAGE/picar_os/routeguard/"
    : > "$STAGE/picar_os/__init__.py"
    : > "$STAGE/picar_os/routeguard/__init__.py"
    az ml online-endpoint create "${ML[@]}" -f "$HERE/endpoint.yml" --set name="$EP"
    az ml online-deployment create "${ML[@]}" -f "$HERE/deployment.yml" --all-traffic \
      --set endpoint_name="$EP" code_configuration.code="$STAGE" model.path="$MODEL_DIR" instance_type="$INSTANCE_TYPE"
    URI="$(az ml online-endpoint show "${ML[@]}" -n "$EP" --query scoring_uri -o tsv)"
    echo "Scoring URI: $URI"
    echo "Put it and the key into the gateway app settings (do not commit the key):"
    echo "  az webapp config appsettings set -g $RG -n <gateway app> --settings AZUREML_ENDPOINT_URL=$URI \\"
    echo "    AZUREML_ENDPOINT_KEY=\$(az ml online-endpoint get-credentials ${ML[*]} -n $EP --query primaryKey -o tsv)"
    echo "Delete after the test window: $0 delete"
    ;;
  delete)
    az ml online-endpoint delete "${ML[@]}" -n "$EP" --yes
    ;;
  *)
    echo "usage: $0 create <model_dir> | delete"; exit 2 ;;
esac
