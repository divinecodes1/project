# VLA teleop dataset

Drive the PiCar-X by hand from the phone app. While you drive, the car records:
- front and rear camera frames
- ultrasonic distance
- grayscale sensor values
- the command it actually executed: speed, steering, camera pan and tilt

Each recording is one **episode** with one task instruction. The episodes become a LeRobot dataset for training the VLA pilot, or a small student policy that runs on the car.

Recorder: [picar_os/teleop_recorder.py](../../picar_os/teleop_recorder.py) · Converter: [convert_to_lerobot.py](convert_to_lerobot.py)

## Record on the car (keyboard over SSH)

```bash
ssh pi@<pi-ip>
sudo systemctl stop picar-os            # the script needs the cameras and motors
cd ~/Documents/project
python3 training/vla/record_teleop.py --task "drive to the red box" --operator <name> --scene lab --lighting daylight
# when finished:
sudo systemctl start picar-os
```

| Key | Action |
|---|---|
| W / S | Faster / slower in 10 % steps; below 0 reverses. **Space** stops. |
| A / D | Steer left / right in 10° steps. **C** straightens the wheels. |
| J / L, I / K | Pan / tilt the camera. **O** centres it. |
| R | Start an episode. Without `--task`, it asks for the task. |
| 1 / 2 / 3 | End the episode as success / failure / discard. |
| E | Erase the last 5 s. |
| X | Emergency stop on/off. |
| Q | Quit. An unfinished episode is saved as failure. |

The script runs PiCar OS's own safety layers (collision, edge, battery, E-stop). The car stops within 0.6 s if the script or SSH connection dies. The screen shows the executed vs joystick command, the sensor readings, any safety intervention, and the episode counters.

A terminal can't detect when a key is released, so speed and steering **stay where you set them**. Press **Space** to stop. A gamepad or the phone app (coming next) gives smoother, proportional control, and smoother driving makes better training data.

Options: `--rate 10` (steps per second; the front camera gives about 10 fps), `--width 320`, `--no-rear`, `--out <dir>`.
Dry run without a car: `--simulate --autodrive 8` records a scripted drive with synthetic sensors and no camera frames. Use it for testing only.

## What gets recorded (10 Hz by default)

| Field | Source |
|---|---|
| `front/NNNNNN.jpg` | IMX500 front camera, 320 px wide, only when a new frame arrived |
| `rear/NNNNNN.jpg` | OV5647 rear camera (kept streaming while recording) |
| `ultrasonic_cm`, `closing_speed`, `sonar_ok` | Filtered ultrasonic range, approach speed, sensor health |
| `grayscale`, `line`, `cliff` | Three raw grayscale channels, line state, floor-edge flag |
| `speed`, `steer`, `pan`, `tilt` | **Executed** command after the safety layers. This is the training target. |
| `joy_speed`, `joy_steer` | Your joystick command, before the safety layers |
| `intervention` | Which safety layer changed the command and why, if one did |

Episode folder: `data/teleop/<YYYYMMDD-HHMMSS>-<task>/` containing `episode.json`, `steps.jsonl`, `front/` and `rear/`.
At 10 Hz with two 320 px cameras, expect roughly 15–20 MB per minute.

## How to record good data

1. **One task per episode, worded the same way every time.**
   Examples: "drive to the red box", "follow the tape to station B", "park next to the chair".
   Fix a small list of task phrasings before you start.
2. **About 50 episodes per task.**
   SmolVLA's guidance is ~50 to start, and 25 was not enough. Vary the start pose, object position, background and lighting across episodes, and record in the room where the car will be used.
3. **Drive like the policy should drive.**
   Drive smoothly, at a low, steady speed. Avoid sudden zig-zags: the model copies you, mistakes included.
4. **Mistakes:**
   - Use **Erase last 5 s** for a short slip.
   - End with **Discard** if the whole run went wrong.
   - End with **Failure** if the run was clean driving but the task wasn't reached. These episodes are kept, but the converter skips them by default.
5. **Include recoveries** (the DonkeyCar advice).
   Some episodes should start slightly off course and show the correction. Keep each correction short, and only record from the moment you start correcting.
6. **Idle time is skipped automatically.** Standing still for more than 2 s isn't recorded, so you can pause to think.
7. **Safety stays on.** If a safety layer overrides you often, slow down. The QA report shows the intervened-step percentage.

## After a session

Copy `data/teleop/` from the Pi to your workstation, then:

```bash
python training/vla/convert_to_lerobot.py qa --src data/teleop          # counts, gaps, advice
pip install lerobot   # pin the version; the converter's LeRobot calls were not verified against the newest release
python training/vla/convert_to_lerobot.py convert --src data/teleop --out datasets/picar_teleop \
    --repo-id <hf_user>/picar_teleop --results success
```

Training runs on a GPU (workstation, Kaggle or Colab), never on the Pi. For a SmolVLA or ACT baseline, see `research_notes/VLA models for small robot cars/data_training_small_cars.md`.
