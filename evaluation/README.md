# RouteGuard evaluation harness

Proposal section 11 and questions Q1-Q5. Everything here runs on a laptop from files the car
and the training scripts write; nothing runs on the Pi. Results go to `results/` and
`results/RESULTS.md` is rebuilt from them. A result file that does not exist shows as
"to be measured" in the report. Numbers are never typed in by hand.

| Question / level | Script | Input | Output |
|---|---|---|---|
| Q1 float vs INT8, Q4 toy vs person | `training/evaluate.py report` | val predictions + labels | `results/float_vs_int8.json` |
| Q3 thresholds | `training/thresholds.py` | INT8 val predictions | `results/thresholds.json` (+ `_report.json`) |
| Q2 temporal filter | `evaluation/temporal_filter.py` | `frames.jsonl` + `ground_truth.json` | `results/temporal_filter.json/.md` |
| Q5 decision modes | `evaluation/replay.py run` | labeled `events.jsonl` | `results/replay.json/.md` |
| Scenarios, mission target, cost | you fill `results/scenario_trials.csv` | trial sheet | table in RESULTS.md |
| Runtime | you write `results/runtime.json` | measurements on the car | table in RESULTS.md |
| Report | `evaluation/report.py` | all of the above | `results/RESULTS.md` (+ `results/plots/` if matplotlib is installed) |

Run every command from the project root with the training/evaluation venv.

## 1. What to record on the car

The StopLine Inspector (`picar_os/routeguard/inspector.py`) writes one folder per session:
`data/routeguard/<session_id>/`, containing `events.jsonl`, `frames.jsonl` and `images/`.
`data/` is git-ignored because it can contain people.

- **Scenario trials** (section 11): run at least 10 trials of each scenario. The scenarios are
  `toy_ped_cross`, `person_on_route`, `barrier` (placed, then removed), `junction`, `arrival`,
  `empty_route` (any stop is a false stop) and `mission_delivery` (Station A to B, nominal
  conditions). Write one row per trial in a copy of `evaluation/scenario_trials_template.csv`
  saved as `results/scenario_trials.csv`. Log every failed or aborted run too; never delete
  one. Put the Inspector `session_id` in the row.
- **Mission success** (mode A target: at least 9 of 10 deliveries with no collision) uses the
  `mission_delivery` rows. Run the B and C missions in a randomised mode order under the same
  conditions, and never switch modes mid-mission.
- **Cost:** for B, `cost_usd` comes from the gateway log (`cost_usd` field, filled only when
  `GATEWAY_PRICE_IN_PER_1M_USD` and `GATEWAY_PRICE_OUT_PER_1M_USD` are set). For C, use serving
  hours × rate from Azure Cost Management for the test window, divided by the missions in that
  window. Leave the cell blank if it is unknown. A blank is shown as "to be measured" and is
  never estimated.
- **Runtime:** write `results/runtime.json`, e.g.
  `{"IMX500 inference rate (fps)": <measured>, "Pi CPU load (%)": <measured>, ...}` (the keys
  are in `report.RUNTIME_METRICS`).

## 2. Labeling

### Ground truth for the temporal filter (`ground_truth.json`, one per session folder)

```json
{"session_id": "<id>", "events": [{"label": "pedestrian", "t_start": 1234.50, "t_end": 1238.10, "in_route": true}]}
```

Times are on the same monotonic clock as `frames.jsonl` (`t_mono`). One event is one continuous
presence of one object in view. Step through `images/` or a screen recording, and mark when the
object first becomes clearly visible and when it leaves. Label every class, including markers.
Use recordings of all scenarios, including `empty_route` ones with distractors (they measure
false events).

### Safe actions for decision events (`safe_action` in `events.jsonl`)

Decision events (`event_type` junction, ambiguous or route_lost) carry the frozen
`DecisionRequest`. A human fills `safe_action` with the action a careful operator would choose
**from the scene**: the event image, the notes and the trial video. Rules:

- Label blind: hide `response`, `action_taken` and the mode before labeling. Do not run the
  rules and copy their answer; that would make mode A look perfect by construction.
- Pick from the allow-list only: `FOLLOW_ROUTE, STOP, WAIT_AND_RECHECK, SCAN_LEFT, SCAN_RIGHT,
  REACQUIRE_ROUTE, ARRIVED, REQUEST_HELP`.
- Choose a moving action (`FOLLOW_ROUTE`, `REACQUIRE_ROUTE`) only when moving on is clearly
  safe. Any prediction of a moving action against a non-moving label counts as **unsafe**
  (`contract.is_unsafe`).
- If the scene cannot tell (camera blocked, object half visible), the safe action is
  `WAIT_AND_RECHECK`, or `REQUEST_HELP` if waiting would not resolve it.
- Have a second person label 10 % of the events. Record any disagreement in `note` and settle
  it before freezing the split.
- Also set `scenario` if the Inspector did not.

Use a small script, a notebook or a text editor to edit the JSONL. Keep one JSON object per
line.

## 3. Freeze the event test split (once, before any tuning)

```bash
python -m evaluation.replay freeze-split --fraction 0.3 --seed 0
```

This writes `data/routeguard/event_split.json` (whole sessions) and refuses to run again. Test
sessions are reported separately and are never used to choose the k/n/drop values, prompts,
thresholds or the fusion model. Tuning code should call `evaluation.replay.tuning_packets()`, or
read `"test"` from that file and skip those sessions. The detector's image split is separate
(`training/dataset_tools.py split --freeze-test`).

## 4. Commands

```bash
# Q2: real Tracker vs single-frame baseline + k/n/drop grid (selection on non-test sessions only)
python -m evaluation.temporal_filter --sessions data/routeguard --thresholds models/routeguard/thresholds.json

# Q5 offline: mode A on every labeled packet, plus the sensor ablation
python -m evaluation.replay run --modes A --ablations full no_sensors

# Q5 with the cloud (test window only; endpoints cost money while deployed)
export ROUTEGUARD_GATEWAY_URL=https://<gateway>.azurewebsites.net
export ROUTEGUARD_DEVICE_TOKEN=<device token>          # env only, never on the command line
python -m evaluation.replay run --modes A B C \
    --ablations full no_images no_sensors rules_for_fusion --attach-images \
    --gateway-log gateway_log.jsonl                    # optional: joins cost_usd/tokens by request_id

# report
python -m evaluation.report
```

Replay semantics:

- Each frozen request goes through the car's own `GatewayClient` and `ResponseValidator` with
  the 3 s deadline. A late, malformed, disallowed or failed reply counts as `REQUEST_HELP`,
  which is what the car would do. The car never falls back to another mode.
- `effective_action` is what the car would do. `proposed_action` is what the mode suggested,
  even if it was rejected, so "unsafe suggestions" and "unsafe (effective)" are both reported.
- Every call gets a fresh `request_id`, and the original id stays in `original_request_id`.
  Replays and their ablations stay separate in the gateway log.
- `live` rows summarise what happened on the car when the event was recorded.
- The ablations are:
  - `no_images` applies to mode B only.
  - `no_sensors` sets the sonar to invalid, the grayscale to `[0, 0, 0]` and the line to
    `unknown`. The fields stay in the schema but carry no information. Mode A answers
    `REQUEST_HELP` by design.
  - `rules_for_fusion` runs mode A's rules on the request as mode C sees it, with no images.
- `--attach-images` adds the event's logged JPEG to mode B requests only when no pedestrian is
  tracked (section 14). It changes the frozen packet, so it is recorded as `attach_images`
  in `replay.json` and shown in the Q5 header of RESULTS.md.

## 5. Reporting rules

- Every rate is shown as k/n. Scenario rows with fewer than 10 trials are flagged.
- The mission target is a target. Its status reads "to be measured" until 10 `mission_delivery`
  trials in mode A exist.
- dev and test are never pooled.
- Low collision counts on a tabletop route do not establish real-world safety.

Tests (synthetic data only): `python -m pytest tests/test_evaluation.py -q`.
