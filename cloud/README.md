# RouteGuard cloud decisions (Part 2, proposal section 10)

Modes B and C let the car ask a cloud model what to do at a junction, an ambiguous event or a lost
route. The car is stopped the whole time. The cloud only suggests one allow-listed action. It never
sets speed, steering or motor timing, and the Pi still checks every reply (late, duplicate, wrong
epoch, malformed or disallowed answers are rejected) before PiCar OS's own safety layers act on it.

```
Pi (GatewayClient, device token)
   │  HTTPS POST /v1/decision   DecisionRequest (contract.py)
   ▼
Gateway  (FastAPI on App Service B1, francecentral, rg-picar-os)
   ├─ mode B ─► Azure OpenAI v1 chat completions, deployment "picar-vla" (gpt-6.1-terra)
   │             strict json_schema (action enum = ACTIONS), low-detail images, reasoning_effort none
   └─ mode C ─► Azure ML managed online endpoint "routeguard-fusion" (fusion MLP, score.py)
                 sends fusion_features(request), 46 floats, never images
```

| File | Purpose |
|---|---|
| `gateway/app.py` | The gateway: token check, request validation, routing, logging |
| `deploy_gateway.sh` / `teardown.sh` | Create or delete the App Service gateway (paid) |
| `fusion/train.py` | Trains the mode-C MLP from labeled `events.jsonl` (section 9 recipe) |
| `fusion/score.py` | Azure ML scoring script (`init`/`run`), also used by `train.py` for the network |
| `fusion/deploy_endpoint.sh`, `endpoint.yml`, `deployment.yml`, `conda.yml` | Azure ML endpoint (paid) |
| `../picar_os/routeguard/cloud_client.py` | Car-side `GatewayClient` (modes B/C) |

## Gateway behaviour

- `POST /v1/decision` needs `Authorization: Bearer <device token>`. The token's sha256 must be in
  `GATEWAY_DEVICE_TOKENS_SHA256`, otherwise the gateway answers 401.
- The body must match `DecisionRequest`: mode B or C, a decision event, known classes and line
  states, three grayscale values, at most 4 images. Anything else is rejected with 422 and a reason.
- Privacy (section 14): a mode B request that has images and any pedestrian track, ahead or in a
  scan, is refused with 422 `images_with_pedestrian`. The car already strips those images, so this
  is a second check. Mode C requests never forward images.
- Provider failure → 502 (504 on timeout) with `{"error": reason, request_id, mission_epoch}` and
  no action. Reasons include `content_filter` (Azure prompt shield or output filter),
  `provider_rate_limited`, `provider_timeout`, `provider_malformed`, `provider_disallowed_action`,
  `mode_b_not_configured` and `mode_c_not_configured`. On the car that reply is "no decision", so
  WAIT_FOR_AI times out to REQUEST_HELP. The gateway never falls back to the other mode.
- Success → `DecisionResponse` with the request's `request_id` and `mission_epoch` echoed,
  `model_version` (`azure-openai:picar-vla:<model>` or `fusion-mlp:<version>`) and `server_time`.
- Logs: one JSON line per request with request_id, mode, event, status, action, latency
  (`provider_ms`, `total_ms`) and token counts if the provider returns them. They never contain
  images or keys. `cost_usd` is filled in only when `GATEWAY_PRICE_IN_PER_1M_USD` and
  `GATEWAY_PRICE_OUT_PER_1M_USD` are set from the current Azure price sheet. Otherwise it stays
  null and nothing is guessed. Mode C cost is serving hours × rate, taken from Cost Management.
- `GET /healthz` returns liveness and the configured modes.
- Mode B prompts are deliberately plain and calm. Azure's jailbreak prompt shield blocked an
  earlier prompt that used all-caps "override" wording.

## Environment variables (App Service settings, never in the repo)

| Variable | Meaning |
|---|---|
| `GATEWAY_DEVICE_TOKENS_SHA256` | Comma-separated sha256 hex of valid device tokens |
| `AZURE_OPENAI_ENDPOINT` | `https://picar-os-ai-042c.openai.azure.com` |
| `AZURE_OPENAI_KEY` | Key of the AI services account (deploy script fetches it with az) |
| `AZURE_OPENAI_DEPLOYMENT` | `picar-vla` (gpt-6.1-terra; the only deployment) |
| `AZUREML_ENDPOINT_URL`, `AZUREML_ENDPOINT_KEY` | Fusion endpoint scoring URI and key (mode C) |
| `GATEWAY_PROVIDER_TIMEOUT_S` | Default 2.5 s, below the car's 3 s deadline |
| `GATEWAY_PRICE_IN_PER_1M_USD`, `GATEWAY_PRICE_OUT_PER_1M_USD` | Optional, for the cost log field |

## Device tokens (issue / revoke)

```bash
TOKEN=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")
python3 -c "import hashlib,sys; print(hashlib.sha256(sys.argv[1].encode()).hexdigest())" "$TOKEN"
```

1. Store `TOKEN` on the Pi only, in PiCar OS secrets as `routeguard_device_token`
   (`data/secrets.json`, mode 600) or in the env var `ROUTEGUARD_DEVICE_TOKEN`.
2. Add the hash to `GATEWAY_DEVICE_TOKENS_SHA256` (comma-separated) in the gateway app settings.
3. To revoke a token, remove its hash and save. App Service restarts with the new list.

## Deploy and tear down (costs money; a team member runs these during test windows)

```bash
cd cloud
GATEWAY_DEVICE_TOKENS_SHA256=<hash> ./deploy_gateway.sh       # prints https://<app>.azurewebsites.net
python fusion/train.py --events ../data/routeguard --out ../models/fusion
fusion/deploy_endpoint.sh create ../models/fusion             # needs an Azure ML workspace (see script)
# copy the scoring URI and key into the gateway app settings (the script prints the command)
...test window...
fusion/deploy_endpoint.sh delete
APP=<app> ./teardown.sh
```

- The gateway is shipped as a zip deploy with the Oryx build. The package holds `app.py`,
  `requirements.txt` and `picar_os/routeguard/contract.py` (with empty `__init__` files), so the
  gateway uses the same contract as the car.
- Costs: the App Service B1 plan bills per hour while it exists. Each managed online deployment
  (one `Standard_DS2_v2` CPU instance) bills per hour even when idle. Azure OpenAI bills per token.
  The Azure ML workspace also creates storage, a key vault and Application Insights. Look up
  current francecentral prices in the Azure pricing calculator and record actual spend per mission
  from Cost Management. No cost figure here is measured yet.
- Set a budget alert once in the portal (Cost Management → Budgets, scope `rg-picar-os`).
- Region policy allows francecentral, swedencentral, spaincentral, austriaeast and uaenorth. The
  scripts use francecentral.

## Fusion model (mode C, section 9)

`train.py` reads `events.jsonl` records that have a `request` and a human `safe_action`, builds
`X = fusion_features(request)` (46 features) and trains an MLP: 46→64→32→8, ReLU, dropout 0.2,
AdamW lr 1e-3, batch 64, at most 200 epochs, patience 20, class-weighted cross-entropy. It uses
5-fold CV grouped by `session_id`, and early stopping runs on a session-disjoint slice of each
training fold. τ is the lowest threshold with zero unsafe (`contract.is_unsafe`) out-of-fold
predictions. Below τ the endpoint answers REQUEST_HELP. `--width-grid 32,64,128` and `--lr-grid`
run the ablation, and the best out-of-fold macro F1 after abstention wins. The final model is
trained on all events for the median best CV epoch. Outputs are `model.pt` (state dict) and
`meta.json` (feature names, action order, widths, τ, CV metrics, data counts). Every metric in
`meta.json` comes from the run. The tests train only on synthetic events.
