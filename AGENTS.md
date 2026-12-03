# AGENTS.md: working on PiCar OS

Knowledge file for AI coding agents (Claude Code, Copilot, Codex, workflow subagents). Read this before changing code. The README is the user guide. This file covers what you need to change the code safely.

## What this is

PiCar OS runs a SunFounder PiCar-X v2.0 (Robot HAT) on a Raspberry Pi 5. It is a real car with motors. A bug here can drive into a wall, a person or off a table. It provides:

- a 20 Hz control loop with safety layers (`picar_os/brain.py`)
- driving behaviours (`modes.py`)
- perception: the IMX500 AI camera at the front and an OV5647 at the rear
- a Flask server and a phone web UI (`server.py`, `web/`)
- AI agents (Claude and Azure OpenAI): a driver agent, Scout and a VLA pilot
- RouteGuard, a course project for an inspection mission (`picar_os/routeguard/`, `training/`, `cloud/`, `evaluation/`)
- teleop dataset recording for VLA training (`teleop_recorder.py`, `training/vla/`)

## Hard rules

1. **Motor safety beats every feature.** Every error path must leave the motors stopped. Never add a code path where an exception, a timeout or bad input leaves the last speed running. The Robot HAT keeps driving at the last PWM value by itself.
2. **Never bypass the safety layers.** Every motion goes through `Brain.tick()`, which applies these in order: mode command, traffic rules, collision guard, edge guard, sonar-health guard, E-stop. New modes return a `Command`. They never call `hw.drive()` directly.
3. **Treat all external input as hostile.** This covers JSON bodies, AI/model output, GPS NMEA, settings files and phone sensors. Validate the type, then check the value is finite, then clamp it. `max(lo, min(hi, nan))` returns `hi`, so NaN becomes full throttle. Use the existing `_finite()` helpers and `math.isfinite`.
4. **Persist safely against power loss.** The battery can die at any moment. Write to a temp file, flush, `os.fsync`, then `os.replace`. Readers must tolerate a torn last line in JSONL files.
5. **Keep code compatible with Python 3.11.** The car runs Raspberry Pi OS Bookworm with system packages (picamera2, robot_hat, picarx, vilib, opencv, numpy, flask). Do not add a dependency without a strong reason. Imports that only exist on the Pi must stay lazy or guarded so that `--simulate` and the tests run anywhere.
6. **Keep secrets out of code and output.** API keys live in `data/secrets.json` (mode 600, gitignored) or in environment variables. Never print them, log them or return them from the API. `data/` is gitignored.
7. **Do not commit or push** unless the user asks. The user reviews and commits.
8. **No paid cloud resources without asking.** Azure runs on a student subscription with a region policy: francecentral, spaincentral, swedencentral, uaenorth or austriaeast. The resource group is `rg-picar-os`, the AI resource `picar-os-ai-042c` (francecentral), and the only model deployment is `picar-vla` (gpt-6.1-terra). The user asked to use that model only.

## Architecture in one screen

```
phone UI (web/) --HTTP :8080 / HTTPS :8443--> server.py (Flask, PIN + CSRF on POST/DELETE)
                                                |
     agent.py / azure_brain.py / scout.py / vla.py / routeguard  (deliberative, slow, cloud)
                                                | Brain API: set_mode, manual_drive, agent_maneuver, set_estop
brain.py  20 Hz loop: sense -> mode.step() -> safety layers -> hw.drive()   (+ LoopWatchdog.beat())
   |            |             |                         |
hardware.py  camera.py   perception.py (thread)    battery.py (thread), gps.py (thread)
(Picarx, I2C RLock, sonar thread)
```

Threads: the brain loop, sonar, perception, camera capture (one per camera), battery, GPS, the speech queue, the voice listener, the agent hub worker, Scout, the VLA pilot, the RouteGuard cloud client, the teleop recorder, the loop watchdog and the Flask request threads.

**Lock order:** always take `brain.lock` before `hw.lock` (an RLock around I2C). Never take `brain.lock` while holding `hw.lock`. Do not do slow work (network calls, JPEG encoding, file I/O, sleeps) inside `brain.lock` or inside `tick()`.

## Motor fail-safe (do not weaken)

| Layer | Where | Trigger |
|---|---|---|
| In-process watchdog | `picar_os/failsafe.py` `LoopWatchdog`, beaten by `Brain._run` after every healthy tick | No tick for 1.5 s while moving, or 8 s at any time. Resets the MCU through its reset GPIO, then `os._exit(70)` |
| systemd watchdog | `picar-os.service`: `Type=notify`, `WatchdogSec=10` | The whole process freezes |
| ExecStopPost | `tools/motor_stop.py` | Any exit: a crash, a kill or a normal stop |
| Boot | `tools/picar-motor-stop.service` | A brownout reboot |

`Hardware.moving` is set before the I2C write, so a write that hangs still counts as moving. `PICAR_WATCHDOG=0` disables only the in-process stall action.

## Where things are

| Area | Files |
|---|---|
| Control and safety | `brain.py`, `modes.py`, `hardware.py`, `failsafe.py`, `battery.py` |
| Server and UI | `server.py`, `settings.py` (`Settings.LIMITS` validation), `secrets.py`, `system.py`, `web/index.html`, `web/app.js`, `web/style.css` |
| AI | `agent.py` (Claude tool use, offline parser, memory), `azure_brain.py`, `azure.py` (Speech, Vision, Maps), `vla.py`, `scout.py`, `speech.py` |
| Perception | `camera.py` (returns None when the frame is older than 2 s), `perception.py`, `vision.py`, `gps.py`, `floorcal.py` |
| Not yet wired into the brain | `fusion.py` (EKF), `mapping.py` (sonar occupancy grid) |
| RouteGuard | `picar_os/routeguard/contract.py` is the shared contract (classes, actions, validator, 46 fusion features). Change it only deliberately; it is the interface between the car, the cloud and evaluation. Design is in `docs/ROUTEGUARD.md` |
| Datasets | `teleop_recorder.py`, `training/vla/record_teleop.py`, `training/vla/convert_to_lerobot.py` (LeRobot v3), `training/` (YOLO11n, IMX500 export) |
| Diagnostics | `tools/blackbox.py` (`record` / `analyze`), `data/failsafe.log`, `journalctl -u picar-os` |
| Deployment | `picar-os.service`, `install_service.sh`, `services.sh`, `run.sh`, `tools/*.service`, `ros/` (ROS 2 bridge) |

Runtime data in `data/` (gitignored): `settings.json`, `secrets.json`, battery history, places, photos, `teleop/`, `blackbox/`, `failsafe.log` and the TLS certificate.

## How to run and test

```bash
./run.sh --simulate --port 8090        # whole app without the car (simulated hardware, no camera frames)
python3 -m pytest -q tests             # on the Pi or Linux
```

On Windows, `hardware.py` imports the Linux-only `pwd` module. Stub it for tests only:

```bash
python -c "import sys,types; sys.modules['pwd']=types.ModuleType('pwd'); import pytest; sys.exit(pytest.main(['-q','tests']))"
```

The current baseline is about 563 passing tests. On Windows, 9 known failures are expected and unrelated to your work:

- `test_azure.py::SecretsTests::test_merge_permissions_env` (chmod)
- `test_azure_brain.py::AzureBrainTests::test_hub_routing` (environment)
- 5 tests in `test_fix_sensors.py` (OpenCV 5 has no `CascadeClassifier`)
- `test_picar_os.py::PerceptionTests::test_scene_static_detects_frozen_image`
- `test_picar_os.py::AgentTests::test_api_key_validation_and_storage`

A change must not add new failures. Every bug fix gets a test. Tests must not touch hardware or the network: mock Azure and Claude calls, and use the `clock=` and `on_stall=` injection points.

Tests cannot check what only the car can show. Say so in your report and list the check the user should run on the car: servo direction, `robot_hat.reset_mcu`, systemd behaviour, camera frame rate or IMX500 firmware load.

## Conventions

- Keep changes small and focused. Fix the bug, add a test, and don't restyle neighbouring code.
- New HTTP endpoints must reject bad input with a 400 (never a 500). Mutating routes go through the existing PIN/CSRF checks, and GET routes must not change state.
- Settings: add the field to `Settings`, add its range to `Settings.LIMITS`, and expose it in the UI when the user needs it.
- Background threads: make `start()` idempotent, have `stop()` join with a timeout, and use a fresh `Event` for each run.
- Network calls: always set a timeout, retry on 429/5xx with backoff (respect Retry-After) and validate response shapes. Never let model output reach the motors unclamped.
- Logging: `log = logging.getLogger("picar.<module>")`. Use `brain.event()` for messages the user should see; it is spoken only when `say=True`.
- Docs: update the README section or the docs file when behaviour changes. Keep the wording plain and short.

## Open decisions (ask the user; don't decide them yourself)

- Should viewing (camera stream, `/api/state`) also require the PIN?
- PIN brute-force lockout, and HTTPS-only.
- Should RouteGuard be allowed to reverse during the route-lost search (there is no rear distance sensor)?
- Should RouteGuard `in_route` use the box centre or box overlap? This changes the contract.
- Making the E-stop interrupt a Claude or Azure request that is in flight.

The roadmap is in [docs/PLAN.md](docs/PLAN.md).
