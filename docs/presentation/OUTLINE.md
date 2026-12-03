# RouteGuard presentation outline

The seven parts the course brief requires, slide by slide, plus the demo. **Every number is a
placeholder** written as `TBD → <file>`: it is filled only from that result file once the run
exists. `results/RESULTS.md` (built by `python -m evaluation.report`) collects most of them. If a
file does not exist at presentation time, the slide says "not measured", never an estimate.

Every rate is shown as k/n with its number of trials (§11). Model and provider versions come from
the same result files.

Timing target: TBD (course slot) → about 1 slide per minute; rehearse in week 8.

---

## Part 1 · Motivation and concept

**Slide 1 · Title.** RouteGuard: on-camera detection and cloud AI decisions for a PiCar-X courier.
Team, course, date.

**Slide 2 · Problem.** A line follower reacts to distance but cannot tell a parcel from a
pedestrian, recognise a junction or know it has arrived. Two practical problems: flickering
single-frame detections and the accuracy cost of INT8 on an on-sensor accelerator.
Visual: photo of the car on the tabletop route with the props.

**Slide 3 · Concept and system diagram.** Station A → Station B; Part 1 offline on the car
(IMX500 → track filter → state machine → safety layers), Part 2 at events only, car stopped
(mode A rules / B Azure OpenAI gpt-6.1-terra / C fusion MLP on Azure ML). Diagram from
`docs/ROUTEGUARD.md` §1.

**Slide 4 · Questions Q1–Q5** as in the proposal; each answered later with a measurement.

## Part 2 · Dataset and training setup

**Slide 5 · Classes and props.** Six classes, role in the mission, cost of an error (§4 table).
Photos of each prop at car height.

**Slide 6 · Recording plan and numbers.**
- Images: TBD → `data/routeguard_dataset/split_manifest.json` (train / val / test counts)
- Boxes per class: TBD → `training/dataset_tools.py check` output
- Pedestrian boxes toy vs person: TBD → same, from `sources.csv`
- Sessions, scenes, backgrounds, lighting: TBD → `sessions.csv`
- Empty-scene share: TBD → `check` output

**Slide 7 · Labeling and QA.** Tool (TBD by team, see `docs/AI_TOOL_STATEMENT.md` §4), every box
checked, 10 % second review: disagreements TBD → review sheet. Thinning to ≤ 2 frames/s. Split
70/15/15 by session, scene and person; test split frozen (sha256 in `test.frozen.json`).

**Slide 8 · Training setup.** YOLO11n from COCO, imgsz 640, 150 epochs / patience 30, batch 16,
AdamW, cos_lr, fliplr 0 (letters on markers), grid lr0 × freeze (3 × 2).
Grid results: TBD → `runs/routeguard/grid_summary.csv`. Chosen run: TBD → `runs/routeguard/export_summary.json`.

## Part 3 · Technical pipeline

**Slide 9 · From training to the sensor.** Ultralytics → `format="imx"`, INT8, calibration on 400
own training images → packerOut.zip + labels.txt → `imx500-package` → `network.rpk` →
Picamera2 IMX500 helper. Box flags (normalisation, x-first order) set explicitly in
`picar_os/camera.py`. Upload time to the sensor: 32–45 s (measured 12 Nov 2026 with the stock
NanoDet); YOLO11n upload time TBD → `results/runtime.json`.

**Slide 10 · Decisions over time.** Track filter (IoU ≥ 0.3, 3-of-5, drop after 8) and the state
machine diagram (§7). Frame counts rescaled to the measured rate: YOLO11n inference rate
TBD → `results/runtime.json`.

**Slide 11 · Decision modes and safety.** Request/response contract, allow-list, validator (late,
epoch, id, duplicate), no fallback, safety layers on top. Gateway and token.

**Slide 12 · Operator console.** Screenshot of the Mission panel (state, tracks, last decision,
validator result, self-check).

## Part 4 · Evaluation and results

**Slide 13 · Detector metrics (INT8 on the IMX500, test split).**
- Per-class precision / recall at the chosen thresholds: TBD → `results/test_eval.json`
- mAP@0.5, mAP@0.5:0.95: TBD → `results/test_eval.json`
- Confusions and failure cases: TBD → `results/float_vs_int8.md` (examples)

**Slide 14 · Q4 toy vs real pedestrians.** Pedestrian recall for toy figures vs people (k/n each):
TBD → `results/float_vs_int8.json` (`pedestrian_recall_by_source`). Example images (faces blurred).

**Slide 15 · Q2 decisions over time.** False events per minute and missed events, single-frame vs
track filter, on the same recordings: TBD → `results/temporal_filter.json`. Delay from appearance
to confirmation: TBD → same. Chosen k / n / drop: TBD → same (selected on non-test sessions).

**Slide 16 · Scenario trials.** Table per scenario (toy pedestrian crosses, person steps on,
barrier, junction, arrival, empty route): successes k/n (n ≥ 10), collisions, false stops:
TBD → `results/scenario_trials.csv` via `results/RESULTS.md`.
Mission target ≥ 9/10 deliveries in mode A: TBD → same.

**Slide 17 · Q5 decision modes A / B / C.** On identical frozen event packets (replay) and in live
missions: macro F1, per-action recall, unsafe suggestions, local rejections, latency p50 / p95,
timeout rate, mission success, cost per mission:
TBD → `results/replay.json` / `results/replay.md`, live runs in `results/scenario_trials.csv`,
cost from Azure Cost Management and the gateway log (`cost_usd` only where prices were set).

**Slide 18 · Ablations.** Without images, without sensor fields, fusion model replaced by rules:
TBD → `results/replay.md` (ablation rows).

**Slide 19 · Runtime.** IMX500 inference rate, Pi CPU load and temperature vs the PiCar OS CPU
detector, detection-to-action latency: TBD → `results/runtime.json`.

## Part 5 · Float vs quantized and the threshold

**Slide 20 · Float vs INT8 (validation set).**

| Model | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|
| YOLO11n float (PyTorch) | TBD → `results/float_vs_int8.json` | TBD → same |
| YOLO11n INT8 (IMX500) | TBD → same | TBD → same |
| Difference (quantization cost, Q1) | TBD | TBD |

State which evaluator the numbers come from (`training/evaluate.py`, with Ultralytics val as a
cross-check) and quote one consistently.

**Slide 21 · What INT8 misses.** Boxes the INT8 model misses but the float model finds:
TBD → `results/float_vs_int8.md` (missed-by section), with example crops.

**Slide 22 · Precision or recall (Q3).** Hazards (pedestrian, barrier, parcel): recall first,
argmax F2 with recall ≥ 0.90. Markers (station_a, station_b, junction): precision first, argmax
F0.5 with precision ≥ 0.90. Floor 0.25.
PR curves with operating points: TBD → `results/pr/pr_<class>.png`.
Chosen thresholds and achieved P / R per class: TBD → `results/thresholds.json`,
`results/thresholds_report.json` (flag any class where the constraint was not met).

## Part 6 · Constraints and limitations

**Slide 23 · Constraints.** One forward sonar beam (about ±15°), limited camera field of view,
nothing at the sides or rear; INT8 cost on small distant markers; scale gap between toys and
people; about TBD → (dataset size) images of one toy-scale scene, so no generalisation to unseen
rooms; cloud adds latency and needs network (advisory only); educational prototype.

**Slide 24 · Safety limits we measured.** Speed at 15 % and 25 %: TBD → `results/runtime.json`.
Worst-case travel after the guard fires and the chosen `danger_distance`: TBD → same
(procedure in `docs/ROUTEGUARD.md` §4). Low collision counts on one route do not establish
real-world safety.

**Slide 25 · Honest failures.** Failed and aborted runs (all logged): TBD → `results/scenario_trials.csv`.

## Part 7 · Improvements and outlook

**Slide 26 · What we would do differently** — written from the results (TBD after week 7): e.g.
more data where recall was lowest (TBD class), side sensing for CornerWatch, measured pan settle
instead of a fixed 0.4 s, attaching the left/right scan images in mode B.

**Slide 27 · Outlook.** TBD by the team.

## Demo

Mode A live, offline (checklist in `docs/ROUTEGUARD.md` §5): Station A → yield to a toy pedestrian
→ yield to a team member → wait at a barrier → junction scan → arrive at Station B. Modes B/C live
if the room has network, otherwise from recorded replays. Backup video ready.

## Back-up slides

- State machine table with every timeout (`docs/ROUTEGUARD.md` §6–7).
- Choices where the proposal was silent (`docs/ROUTEGUARD.md` §7).
- AI tool statement (`docs/AI_TOOL_STATEMENT.md`).
- Cost breakdown: TBD → Azure Cost Management export.
