# RouteGuard on PiCar OS

RouteGuard is the ASE-M-2 course project (Winter Term 2026/27) built on this car: a six-class
YOLO11n detector running on the Raspberry Pi AI Camera (Sony IMX500), decisions over time on the
Pi, and a comparison of three decision modes at junctions and ambiguous events. The proposal
(revision 4) is [RouteGuard_Complete_Project_Proposal.pdf](RouteGuard_Complete_Project_Proposal.pdf);
the course brief is [ASE_M100_project_work.pdf](ASE_M100_project_work.pdf). Section numbers below
(§) refer to the proposal.

This page is the map: what runs where, which file does what, the week-by-week runbook, the
stopping-distance calibration, the demo checklist and the safety rules. The step-by-step commands
live in [training/README.md](../training/README.md) (detector), [cloud/README.md](../cloud/README.md)
(gateway, modes B and C) and [evaluation/README.md](../evaluation/README.md) (results).

> **Results.** No result is reported here. Every mAP, frame rate, latency, success rate and cost
> is *to be measured* and comes from the result files listed in
> [presentation/OUTLINE.md](presentation/OUTLINE.md). Tests use synthetic data only.

## 1. Architecture

```
                 Part 1: on the car, offline                         Part 2: cloud, only while stopped
 ┌───────────────────────────────────────────────────────────────┐
 │ IMX500 AI Camera  YOLO11n INT8 (models/routeguard/network.rpk)│
 │   boxes + classes + scores in each frame's metadata           │
 │        │ camera.py: decode (bbox_normalization, order "xy"),  │
 │        │ keep every box >= 0.25 (MIN_THRESHOLD) in ai_raw     │
 │        ▼                                                      │
 │ Track filter (tracker.py)  per-class thresholds, IoU >= 0.3,  │
 │   3-of-5 confirm, drop after 8 misses -> confirmed tracks     │
 │        ▼                                                      │
 │ Mission state machine (mission.py) ◄── sonar, floor sensors,  │
 │   SELF_CHECK, FOLLOW_ROUTE, YIELD,       self-check           │
 │   BLOCKED, JUNCTION (CornerWatch),                            │      ┌──────────────────────────────┐
 │   WAIT_FOR_AI, ARRIVED, REQUEST_HELP,    DecisionRequest ─────┼─────►│ Gateway (FastAPI, App Service)│
 │   FAULT                                  (at junction /       │ HTTPS│  device token, schema check   │
 │        │                                  ambiguous /         │      │  B ─► Azure OpenAI picar-vla  │
 │        │  ◄── decision mode A: rules.py   route lost)         │      │       (gpt-6.1-terra)         │
 │        │  ◄── ResponseValidator ◄─────── DecisionResponse ◄───┼──────│  C ─► Azure ML fusion MLP     │
 │        ▼      (late, epoch, id, duplicate, allow-list)        │      └──────────────────────────────┘
 │ RouteGuardMode (routeguard/mode.py)                           │
 │   follow_line -> LineFollowMode steering, speed <= cap        │
 │   stop        -> speed 0 (every state except FOLLOW_ROUTE)    │
 │   pan         -> CornerWatch (-45°, +45°, 0°)                 │
 │        ▼                                                      │
 │ PiCar OS safety layers (brain.py, 20 Hz): traffic rules ->    │
 │   collision guard (stopping distance + TTC) -> sonar fault -> │
 │   edge guard -> stuck guard -> battery -> E-STOP -> motors    │
 │                                                               │
 │ StopLine Inspector (inspector.py): data/routeguard/<session>/ │
 │   events.jsonl, frames.jsonl, images/NNNNN.jpg                │
 └───────────────────────────────────────────────────────────────┘
   Operator console: phone app › Autopilot › RouteGuard mission
```

### Data flow on every brain tick (20 Hz)

1. `brain.tick` reads sonar (median of 3), floor sensors and line state, then calls the active
   mode's `step`.
2. `RouteGuardMode.step` → `RouteGuard.tick`: if the camera has a **new** IMX500 result
   (`Camera.ai_raw` sequence number changed) it goes once into `Tracker.update` and once into
   `frames.jsonl`. The IMX500 runs at its own rate (about 23 inferences/s for the stock NanoDet
   measured on 12 Nov 2026; YOLO11n to be measured), so a result can be seen by several ticks but
   is counted once.
3. A `MissionInput` is built: confirmed tracks, sonar distance and validity (`hw.sonar_ok`),
   grayscale, line, `detector_ok` (model loaded and a result in the last 1.0 s) and the self-check
   (camera, model, calibration, network for B/C).
4. `Mission.step` returns a `MissionOutput` (state, drive, speed cap, pan, status).
5. The adapter turns it into a `Command`: steering from PiCar OS `LineFollowMode`, speed clamped
   to `[0, cap]` while following and `[-cap, cap]` while re-acquiring the line (PiCar OS searches
   by reversing towards the side it lost), and speed 0 in every state except FOLLOW_ROUTE. The
   mission enforces this too; the adapter checks it again at the last step.
6. The brain applies its safety layers on top, then drives the motors and the camera pan.

### Data flow at a decision event

Junction (after the CornerWatch scan), ambiguous evidence (sonar sees something close that no
confirmed hazard explains) or route lost: the car is already stopped. The mission builds a
`DecisionRequest` (contract.py) and submits it to the client chosen at mission start:

| Mode | Client | Where it runs | Images |
|---|---|---|---|
| A | `LocalRulesClient` (rules.py) | on the Pi, offline | none |
| B | `GatewayClient` + `JunctionImageClient` (mode.py) | gateway → Azure OpenAI `picar-vla` (gpt-6.1-terra) | one junction JPEG, never when any pedestrian track is present |
| C | `GatewayClient` (cloud_client.py) | gateway → Azure ML managed online endpoint (fusion MLP) | never (46 features from `fusion_features`) |

Every reply goes through `ResponseValidator` (late > 3 s on the Pi's monotonic clock, wrong
`request_id`, wrong `mission_epoch`, duplicate, malformed, action not on the allow-list). A
rejected reply or no reply within 3 s ends in REQUEST_HELP. There is **no fallback** to another
mode during a mission (§10), so every failure stays attributable to its mode. The cloud never sets
speed, steering or motor timing: it can only pick one of the eight allow-listed actions, and the
mission maps that action onto its own states.

## 2. Components → files

| Component (§4) | File | Notes |
|---|---|---|
| Shared contract: classes, actions, states, parameters, request/response, validator, log formats | `picar_os/routeguard/contract.py` | Imported everywhere; never redefined |
| IMX500 detector reader | `picar_os/camera.py` (`select_ai_model`, `Camera._open_ai`, `Camera._parse_ai`) | `rg_detector = routeguard` loads `models/routeguard/network.rpk` + `labels.txt`; YOLO flags set explicitly |
| Track filter | `picar_os/routeguard/tracker.py` | Thresholds from `models/routeguard/thresholds.json`, rescaled to the measured inference rate at mission start |
| Mission state machine, YieldSense, CornerWatch | `picar_os/routeguard/mission.py` | Pure logic with an injected clock |
| Decision mode A | `picar_os/routeguard/rules.py` | Deterministic, one `reason_code` per branch |
| Decision modes B/C, car side | `picar_os/routeguard/cloud_client.py` | Background thread, timeout = deadline, token from secrets |
| Gateway | `cloud/gateway/app.py` | Token check, schema check, routing, logs without images or keys |
| Fusion model (mode C) | `cloud/fusion/train.py`, `cloud/fusion/score.py` | §9 recipe, τ abstention |
| StopLine Inspector | `picar_os/routeguard/inspector.py` | Never raises into the mission |
| PiCar OS integration | `picar_os/routeguard/mode.py` | `RouteGuardMode` (hidden mode), `RouteGuard` controller, `CameraDetections`, `JunctionImageClient` |
| Line following | `picar_os/modes.py` `LineFollowMode` | Reused unchanged |
| Safety layers | `picar_os/brain.py` | Unchanged; RouteGuard runs under all of them |
| Operator console | `web/index.html`, `web/app.js`, `web/style.css` (Autopilot › RouteGuard mission) | Mode A/B/C (locked while a mission runs), target, start/stop, state, tracks, last decision, log link |
| HTTP API | `picar_os/server.py` | See below |
| Settings / secrets | `picar_os/settings.py`, `picar_os/secrets.py` | `rg_*` settings; `routeguard_device_token` ↔ `ROUTEGUARD_DEVICE_TOKEN` |
| Dataset, training, export, thresholds | `training/` | [training/README.md](../training/README.md) |
| Evaluation (Q1–Q5) | `evaluation/` | [evaluation/README.md](../evaluation/README.md) |

### Settings (`data/settings.json`, Mission panel › Mission settings)

| Setting | Values | Meaning |
|---|---|---|
| `rg_decision_mode` | `A` (default), `B`, `C` | Mode used by the next mission. Changeable only while no mission runs |
| `rg_target_station` | `station_b` (default), `station_a` | Destination marker |
| `rg_detector` | `stock` (default), `routeguard` | IMX500 network loaded at start-up. **Restart PiCar OS to apply** |
| `rg_route_speed` | 5–25 %, default 15 | Line-following speed during a mission. 25 % is the upper bound because the stopping distance is measured at 15 % and 25 % only |
| `rg_gateway_url` | `https://…` | Gateway for modes B and C. Plain `http://` is accepted only for `localhost` |

The device token is a secret: set it in Mission settings › Device token (write-only) or with the
`ROUTEGUARD_DEVICE_TOKEN` environment variable. How to issue and revoke tokens:
[cloud/README.md](../cloud/README.md#device-tokens-issue--revoke).

### HTTP API

All POSTs need `Content-Type: application/json` (and `X-Pin` if `PICAR_OS_PIN` is set), like every
other PiCar OS write call. Errors are `{"error": "..."}` with 400 (bad input), 409 (not allowed now,
for example E-STOP active or a mission running) or 404.

| Method | Path | Body / query | Returns |
|---|---|---|---|
| GET | `/api/routeguard/status` | | state, mode, target, epoch, reason, moving, confirmed tracks, last decision + validator result, self-check, detector (source, version, measured fps, thresholds version, note), session id and log URL |
| POST | `/api/routeguard/start` | `{"target": "station_b", "mode": "A"}` | status. Switches the brain into the hidden `routeguard` mode, stops the VLA pilot |
| POST | `/api/routeguard/stop` | `{}` | status. Mission → IDLE, brain → manual |
| POST | `/api/routeguard/mode` | `{"mode": "B"}` | status. 409 while a mission runs |
| POST | `/api/routeguard/token` | `{"token": "..."}` (empty removes it) | `{"ok", "token_set"}` |
| GET | `/api/routeguard/events` | `?session=<id>&limit=500` | that session's events (request images replaced by a count); without `session`: the list of sessions |
| GET | `/api/routeguard/image` | `?session=<id>&name=00001.jpg` | an event image |

E-STOP (the red button) works as before: it switches the brain to manual, which ends the mission
(the controller notices that its mode is no longer active and stops the mission with a logged
reason).

### Files on the car

| Path | Written by | Content |
|---|---|---|
| `models/routeguard/network.rpk` | `imx500-package` on the Pi | INT8 network for the IMX500 |
| `models/routeguard/labels.txt` | export | The six classes in contract order; anything else is refused and the stock model is loaded with a warning |
| `models/routeguard/thresholds.json` | `training/thresholds.py` | Per-class thresholds and `detector_version`. Missing → SELF_CHECK fails "calibration" |
| `data/routeguard/<session>/events.jsonl` | Inspector | One `EventRecord` per state change and per decision (full request and response, latency, action taken, rejection reason) |
| `data/routeguard/<session>/frames.jsonl` | Inspector | Every detector frame (raw detections ≥ 0.25) for the temporal-filter evaluation |
| `data/routeguard/<session>/images/` | Inspector | One JPEG per event. Contains people: private, never shared unblurred (§14) |

## 3. Week-by-week runbook (§13)

| Week | Work | How | Exit evidence |
|---|---|---|---|
| 1 | Car setup and calibration, stock IMX500 model, props, markers, consent notes, demo-room photos, **active cooler fitted** | Garage › Calibrate (servos, floor sensors, edge "air" + "dark" samples); [training/README.md › Week 1](../training/README.md) | Stock detector running on the IMX500 (Garage shows `imx500` detection) |
| 2 | Record and label the 400-image pilot, first YOLO11n fine-tune, export, run on the car, measure its frame rate | [training/README.md › Week 2](../training/README.md); copy `network.rpk` and `labels.txt` to `models/routeguard/`, set `rg_detector = routeguard`, restart; read the measured fps in the Mission panel | Own model running on the car; fps written to `results/runtime.json` |
| 3 | Bootstrap data, 3 × 2 training grid, float vs INT8, PR curves, thresholds | [training/README.md › Week 3](../training/README.md); copy `results/thresholds.json` to `models/routeguard/thresholds.json` | Versioned dataset, `results/float_vs_int8.md`, thresholds |
| 4 | Mission in desk mode, then on the tabletop route; **stopping-distance calibration** (section 4 below). Part 2: gateway and mode B | Mission panel, mode A; [cloud/README.md](../cloud/README.md) for the gateway (costs money: test window only) | Mission in desk mode and on the route; mode B answers on a stopped car |
| 5 | Part 1 scenario trials (≥ 10 each), frozen test evaluation; record event sequences for Part 2 | [evaluation/README.md › What to record](../evaluation/README.md); log every trial in `results/scenario_trials.csv`, including failures | Part 1 results; labeled `events.jsonl` |
| 6 | Train the fusion model, deploy mode C, missions in all three modes | `cloud/fusion/train.py`, `cloud/fusion/deploy_endpoint.sh` ([cloud/README.md](../cloud/README.md)) | Mission in each mode |
| 7 | Replay comparison, live missions in randomised mode order, ablations, injected failures; **tear down paid resources** | `python -m evaluation.replay ...`, `cloud/teardown.sh` | `results/replay.md`, cost report |
| 8 | Dry run in the demo room, presentation, AI tool statement, documentation, rehearsal | Section 5 below; [presentation/OUTLINE.md](presentation/OUTLINE.md); [AI_TOOL_STATEMENT.md](AI_TOOL_STATEMENT.md) | Submission and demo |

## 4. Stopping-distance calibration (§7, §9)

The collision guard blocks forward motion when the filtered sonar distance is below
`danger_distance + 0.3 × speed` cm. Those are uncalibrated PiCar OS defaults. The rule from §9 is

```
d_stop ≥ v × t_local + d_brake + 5 cm
```

with `v` the speed in cm/s, `t_local` the worst-case delay from "obstacle inside the threshold"
to "motors told to stop" (sonar period + median-of-3 filter + one 50 ms tick), `d_brake` the
distance the car rolls after the stop command, and 5 cm margin. Measure it; do not compute it from
data sheets.

Do this on the demo surface, with a charged battery (voltage changes speed), wheels-lifted first,
then on the floor with a soft board (cardboard) as the obstacle.

1. **Speed.** Mark 100 cm of straight tape. Run the line follower (Autopilot › Line follow) at
   `line_speed = 15`, time the 100 cm with a phone video (count frames), 5 runs. Repeat at 25.
   `v = 100 cm / t`. Record both in `results/runtime.json` (`"speed_15_cm_s"`, `"speed_25_cm_s"`).
2. **Combined delay + braking (the number that matters).** Set `danger_distance` high (e.g. 60),
   drive straight at the board at 15 %, and let the collision guard stop the car. The intervention
   message logs the distance at which it fired (`obstacle N cm ahead`, Autopilot › Decisions).
   Measure the final gap to the board with a ruler. `d_travel = d_fired − d_final` is
   `v × t_local + d_brake` measured as a whole. 10 runs per speed; keep the **worst** one.
3. **Threshold.** `d_stop(v) = worst d_travel(v) + 5 cm`. Choose `danger_distance` so the guard
   fires early enough at both speeds: `danger_distance = max over v of (d_stop(v) − 0.3 × v%)`,
   rounded up. Keep `safe_distance > danger_distance`.
4. **Check.** 10 approaches at 15 % with the new value: the car must stop with at least 5 cm left
   every time. Record the runs. If it does not, lower the speed rather than the margin.
5. **Consistency.** Mode A treats sonar closer than 30 cm (`rules.OBSTACLE_CM`) as "something
   ahead". If the calibrated stopping distance at route speed exceeds 30 cm the collision guard
   fires first; that is safe, but report it, because the ambiguous-event path is then never
   reached at that speed.

Put the measured values and the chosen `danger_distance` into the presentation (Part 6,
constraints) and into `results/runtime.json`.

## 5. Demo checklist (§3)

**One week before**
- [ ] Dry run **in the demo room**: same background, light and distances as the demo. Record a
      session there; check the confirmed tracks in the Mission panel for every prop.
- [ ] Floor sensors calibrated in the demo room (line + floor, plus "dark" with the tape and "air"
      for the edge guard; RouteGuard keeps the edge guard on).
- [ ] Stopping distance measured on the demo surface (section 4).
- [ ] Backup video of a full mode A mission recorded.
- [ ] Recorded replays for modes B and C ready (`results/replay.md`) in case the room has no network.

**On the day**
- [ ] Battery charged; active cooler running; battery switch within reach.
- [ ] `models/routeguard/{network.rpk,labels.txt,thresholds.json}` present, `rg_detector = routeguard`,
      PiCar OS restarted **at least a minute before** the demo (network upload measured at 32–45 s).
- [ ] Mission panel: self-check chips camera, model, calibration (and network for B/C) green; no
      warning note under them; detector source `routeguard`; thresholds version shown.
- [ ] Wheels-lifted run in desk mode: walk a toy pedestrian across, the state goes YIELD and
      back; the wheels stop.
- [ ] Route speed 15 %. People step only in front of the car at that speed.
- [ ] Modes B/C only: gateway deployed (test window), `/healthz` answers, device token set,
      `rg_gateway_url` set. Afterwards: `cloud/teardown.sh` and `cloud/fusion/deploy_endpoint.sh delete`.
- [ ] Mode change only between missions (the selector is locked while a mission runs).

**Demo mission (mode A, offline):** select Station B → Start. The car leaves Station A, yields to a
toy pedestrian, then to a team member stepping onto the route, waits at a barrier until it is
removed, stops and looks at the junction, and stops at Station B. Fallback if the floor is
unsuitable: the same scenarios in desk mode.

## 6. Safety rules

1. **The safety layers are on top of everything.** RouteGuardMode is an autonomous PiCar OS mode
   with the cliff guard on. Traffic rules, the collision guard (stopping distance + time to
   collision), the sonar-fault stop, the edge guard, the stuck guard, the battery limits and E-STOP
   all apply after the mission's command. No decision can make the car faster or closer than they
   allow.
2. **The cloud never drives.** Modes B and C return one allow-listed action. They never set speed,
   steering or motor timing, and they are asked only while the car is stopped.
3. **Only FOLLOW_ROUTE moves.** Every other mission state outputs speed 0; this is checked in
   `Mission.step` and again in the adapter. Speed is capped at `rg_route_speed` (≤ 25 %).
4. **Every wait ends stopped.** SELF_CHECK 60 s → FAULT; BLOCKED and YIELD 20 s → REQUEST_HELP;
   WAIT_FOR_AI 3 s → REQUEST_HELP; line re-acquisition 2 s → REQUEST_HELP; at most 3 re-checks per
   stop; detector silent for 1 s or sonar invalid for 0.5 s → FAULT.
5. **No fallback between modes during a mission.** A failed mode ends in REQUEST_HELP. Modes
   change only while no mission runs.
6. **Fail closed.** Missing model, labels that do not match the classes, missing thresholds,
   uncalibrated floor sensors, an unreachable gateway or a missing token stop the mission at
   SELF_CHECK (or refuse to start it) with the reason shown.
7. **People.** Only consenting team members, only in front of a car at 15 %. Mode B never sends an
   image while any pedestrian track is present (checked on the car twice and again at the
   gateway). Session images stay private and are blurred before sharing (§14).
8. **Hardware.** Wheels lifted for first tests, then a bounded area away from edges and stairs. A
   software stop cannot cut power if the Pi freezes: the battery switch stays within reach.
9. **Secrets.** Provider keys live only in the gateway's app settings. The car holds one revocable
   device token (`data/secrets.json`, mode 600, or the environment). Nothing secret is in the repo.

## 7. Choices where the proposal is silent

Filled with the simplest option consistent with the proposal; the team should confirm them.

| Gap | Choice | Where |
|---|---|---|
| SELF_CHECK timeout | 60 s (model upload measured at 32–45 s) | `mission.py` |
| YIELD timeout | Same 20 s as BLOCKED, then REQUEST_HELP | `mission.py` |
| Sonar invalid | 0.5 s while following → FAULT; stopped meanwhile | `mission.py` |
| "Ambiguous" event | Sonar < 30 cm with no confirmed in-route hazard track | `mission.py`, `rules.py` |
| Re-asking | At most 3 re-checks per stop, then REQUEST_HELP. The budget resets only once the car moves on with a clear sonar, so a mode that keeps answering FOLLOW_ROUTE with something < 30 cm ahead ends in REQUEST_HELP instead of looping | `mission.py` |
| Route lost | Decision event in all modes; REACQUIRE creeps at half route speed (LineFollowMode's reverse search) for ≤ 2 s | `mission.py`, `mode.py` |
| CornerWatch veto | A moving action after a scan that saw a hazard becomes WAIT_AND_RECHECK; both are logged | `mission.py` |
| Detector health | No IMX500 result for 1.0 s = detector failure | `mode.py` |
| "Calibration" self-check | Floor-sensor reference differs from SunFounder's default **and** `thresholds.json` is present and valid (a value that is not finite or ≥ 1 would switch a class off, so the file counts as missing) | `mode.py`, `tracker.py` |
| Network self-check | One `GET /healthz` (5 s timeout) at mission start, plus URL and token present | `mode.py` |
| Mode B images | One centre-view JPEG after the junction scan, junction events only; none if any pedestrian is a confirmed track, an unconfirmed track or a raw box ≥ 0.25 in the newest frame | `mode.py` |
| Rejected cloud reply reason | Transport failures are logged as `error:<reason>` (e.g. `error:timeout`), not `malformed`, so the evaluation counts timeouts correctly | `mission.py` |
| Inspector on the car | Events, images and frames are written by a background thread; the control loop only enqueues (a full queue drops and counts the entry) | `inspector.py`, `mode.py` |
| Station A | Not checked at SELF_CHECK (§4 calls it a start-position check); could become a self-check key | — |
| Tilt | The mission leaves camera tilt at the operator's setting; set it once for the route | — |

## 8. Tests

```
python -m pytest tests/test_routeguard_runtime.py tests/test_routeguard_cloud.py \
       tests/test_routeguard_integration.py tests/test_routeguard_review.py \
       tests/test_training_tools.py tests/test_evaluation.py -q
```

All synthetic, no hardware or network. `tests/test_routeguard_integration.py` drives the adapter
with a fake detector and a fake brain: speed 0 outside FOLLOW_ROUTE (including a 3000-tick random
run), the speed cap, CornerWatch pans, a silent cloud ending in REQUEST_HELP without fallback,
E-STOP ending the mission, the session log, settings validation, model selection and YOLO box
decoding. `server.py` itself needs Linux and Flask; its RouteGuard routes call the controller
methods those tests cover.
