# PiCar-X VLA Model Architecture

**Status:** Proposed design for PiCar OS  
**First mission:** Follow the marked route to Station B and stop.

The Vision-Language-Action (VLA) system turns a language instruction into a sequence of driving decisions. The existing Azure OpenAI deployment resolves the instruction into a goal. The Raspberry Pi turns that goal into short, bounded driving requests using the front Sony IMX500, the rear RGB camera, the front ultrasonic sensor, and the three grayscale channels. The 20 Hz PiCar OS control loop applies its motor safety checks on every tick.

## Deployment architecture

```mermaid
flowchart TD
    Goal["Operator instruction"] --> Planner["Azure OpenAI picar-vla · goal planner"]
    Front["Front Sony IMX500 camera"] -->|"RGB · event snapshot"| Planner
    Front -->|"RGB · fresh frames"| Vision["Visual encoder on Raspberry Pi"]
    Front -->|"On-sensor detections"| Tracks["On-Pi object tracker"]
    Rear["Rear RGB camera"] --> Vision
    Planner -->|"Intent and target"| Context["Validated goal context"]
    Vision --> Policy["Goal-conditioned temporal policy"]
    Tracks --> Policy
    Context --> Policy
    Sensors["Front ultrasonic and grayscale sensors"] --> Policy
    Sensors --> Brain["Brain.tick · 20 Hz"]
    Policy -->|"Expiring drive request"| Mode["Local VLA mode"]
    Mode --> Brain
    Brain --> Motors["Steering and motors"]
    Brain -->|"Applied commands and overrides"| Policy
```

| Component | Execution | Responsibility |
|---|---|---|
| IMX500 detector | Front camera sensor | Run a packaged object detector and emit timestamped boxes, labels and scores. The RouteGuard six-class model is a starting point for the Station B task when a validated export is available. |
| Visual and sensor fusion | Raspberry Pi 5 | Encode RGB and sensor history, associate the target with current observations, and predict a driving intent. |
| Goal planner | Existing Azure OpenAI deployment, `picar-vla` | Interpret the instruction and return an allow-listed intent and target. Request new context at mission start or a stopped replanning event. |
| Control and safety | PiCar OS | Resolve allowed intents to local commands, enforce command expiry, and apply the existing tick-level checks. |

The current VLA pilot sends a front frame and a text observation to a remote model and receives timed speed and steering chunks. The proposed pilot receives a structured goal from Azure and issues driving requests locally. [Current VLA implementation](../picar_os/vla.py)

## Observation contract

Build observations around a monotonic timestamp on the Pi. Select the newest sample from each stream at or before that timestamp. Keep capture time, frame sequence, sample age and validity alongside each sample. Reusing an image preserves its original capture time and sequence. A synchronized observation can contain different capture times across cameras.

| Stream | Input to the policy | Handling |
|---|---|---|
| Front RGB | One RGB image resized with aspect ratio preserved to fit 160 × 120 | Treat it as required for learned driving. Expired frames stop the policy's driving requests. |
| Front detections | Up to 12 track records with class, normalized box geometry, score, age and route membership where available | Use detector-frame timestamps. Distinguish an empty detection result from a missing result. Prioritize hazards and the requested target when preparing the policy input. |
| Rear RGB | One RGB image resized with aspect ratio preserved to fit 160 × 120 | Use a separate view identity, age and validity mask. For invalid frames, zero the encoded features and set the mask. Rear RGB is optional for the first mission. |
| Front ultrasonic | Normalized distance, validity, and closing rate with its own validity | Derive closing rate only from valid timestamped samples. Pass the original reading to PiCar OS safety logic independently. |
| Grayscale sensors | Three calibrated channel values, line state and edge status | Use the saved calibration. Required calibration or line data failures stop line-follow requests. |
| Control state | Camera pan and tilt, previous requested and applied commands, safety override flags | Record applied commands after safety checks. Associate camera geometry with the frame that used it. |
| Goal | Intent, target ID and optional reference region | Bind a region to its source frame. Resolve it to fresh local evidence before using it for motion. |

The ultrasonic sensor covers forward clearance. Rear RGB supplies scene context. The first release is forward-only. A later reverse capability requires a separate hardware and safety decision.

## Model design

### Language grounding

For an instruction such as *Follow the marked route to Station B and stop*, the planner returns a small record:

```json
{
  "intent": "follow_marked_route",
  "target": "station_b",
  "reference_region": null
}
```

The Pi assigns the active mission ID and records the request time and source frame. Check each reply against the active request and an allow-list of supported goals. In the first mission the target is a known class, so the Pi uses live Station B tracks for confirmation. A planner reply may describe the intended target. Arrival requires current local observations and the mission's arrival checks. Unsupported instructions or a missing plan at startup leave the car stopped.

### Visual encoders and sensor fusion

Use a compact convolutional encoder with shared weights for both views. Keep spatial structure through the last convolution stage and project a small spatial grid into a 64-dimensional feature for each view. This retains coarse left-right position for steering decisions. Attach view identity, freshness and validity after projection. Use separate camera calibration and orientation metadata for each view.

Use a small MLP for the ultrasonic, grayscale and control-state channels. Encode each tracked detection with class embeddings and numeric features. Pool the tracks into a fixed-width scene vector, with a separate embedding for the live goal-matching track. Encode the planner's validated intent and target with a categorical embedding. Feed the concatenated features into a 128-unit GRU over the last four observation steps.

| Design choice | Prototype starting point |
|---|---|
| Visual input | Two 160 × 120 RGB views |
| Visual feature width | 64 values per view before view and validity metadata |
| Track budget | 12 tracks per observation, with masks for padding |
| Temporal history | Four observation steps at a target policy rate of 10 Hz |
| Recurrent width | 128 GRU units |
| Command expiry | 200 ms initial target, evaluated against measured latency and control behavior |

Use the same preprocessing, modality masks and frame-selection rules for training and serving. During training, include realistic rear-frame dropout and delayed samples. Reset history at mission changes and after timing discontinuities so the new goal starts from current evidence. These dimensions and timing values need profiling before a car trial.

### Action heads

The policy predicts an intent from `stop`, `follow_line`, and `approach_target`. It also predicts normalized forward speed and steering for applicable intents. Use the existing line-following controller to generate steering for `follow_line`. For `approach_target`, require a fresh live target and use bounded requests. Arrival criteria stay in the local mission state machine.

Each request carries the active mission ID, observation timestamp, and expiry time. Validate finite outputs and clamp them to the calibrated bounds before creating a mode command. Keep the local inference worker asynchronous so a delayed prediction cannot block the 20 Hz tick.

## Runtime behavior

| Condition | Local behavior |
|---|---|
| No valid goal at mission start | Remain stopped. |
| Front frame is stale or a required detector result is stale | Invalidate the current request and stop. |
| A needed grayscale or ultrasonic reading is invalid | Stop the dependent maneuver and let the existing health and edge checks enforce their rules. |
| Optional rear frame is unavailable | Mask the rear branch and continue only if the active behavior's required inputs are valid. |
| Output is malformed, expired or belongs to a prior mission | Discard it and stop. |
| Predicted intent is uncertain or the local target disappears during approach | Stop and obtain fresh evidence before continuing. |
| Existing safety guard or E-stop intervenes | Apply the guard immediately. Invalidate the prior learned request before considering new motion. |
| Planner timeout during a required replan | Remain stopped and report the unresolved goal. |

All commanded motion passes through the existing mode and safety path. Test frame freshness and command expiry at the point where commands are consumed. Keep file I/O, encoding and network requests outside the control tick. [Control loop](../picar_os/brain.py) · [Hardware watchdog](../picar_os/failsafe.py)

## Training data and objectives

1. **Collect teleop sessions.** Record representative Station B routes, clutter, blocked routes, line loss, safe stops and target approach from different viewpoints. Log the instruction, active target, two camera streams, sensor validity, camera pose, requested and applied actions, and intervention reason. Include complete trajectories and failed attempts.
2. **Freeze session splits before building temporal windows.** Keep similar route layouts, sessions and operators grouped where possible. Record detector version, camera calibration and firmware configuration with each session.
3. **Label maneuver intent.** Mark when the operator follows the route, approaches the target or stops. Review interventions so deliberate stops and emergency overrides remain interpretable. Keep ambiguous labels out of the corresponding supervised loss.
4. **Train behavior cloning.** Use cross-entropy for intent and a masked Huber loss for speed and steering only where the corresponding action is meaningful. Monitor stop recall and false-stop rate together. Fit any confidence gate on validation sessions.
5. **Add rear context as an ablation.** Compare front RGB plus sensors, front RGB plus detector tracks and sensors, then both RGB views plus tracks and sensors. Keep training splits and acceptance scenarios fixed across variants. Retain the rear branch where results show a benefit on a defined task.

The current LeRobot converter provides front video, robot state and optional rear video. It can reuse stale images and fills an unavailable initial rear image with zeros. Add explicit timestamp and validity fields to the training representation before using it for this architecture. [Teleop recorder](../picar_os/teleop_recorder.py) · [LeRobot conversion](../training/vla/convert_to_lerobot.py)

## Evaluation and bring-up

| Stage | Evidence to collect |
|---|---|
| Offline replay | Goal completion predictions, per-intent precision and recall, false stops, unsafe motion requests, and comparisons with the existing line-following baseline. Test stale frames, frozen frame sequences, lost targets, invalid sonar and mission ID changes. |
| Pi performance | Camera FPS per stream, p50 and p95 observation-to-command latency, maximum command age, tick jitter, CPU load and temperature with both cameras and the IMX500 model active. |
| Wheels lifted | Verify steering direction, positive-only motion in the prototype, E-stop, rear camera masking and expiry when the inference worker stalls. |
| Controlled route trials | Measure successful arrivals, interventions, false stops, stopping behavior and failures under representative lighting and obstruction scenarios. Record denominators and retain failed runs. |

Begin with the existing local line follower as the baseline for the Station B mission. Then add goal grounding and the front perception policy before enabling rear fusion. Review measured stopping behavior and timing together before increasing speed or expanding the set of supported goals.

