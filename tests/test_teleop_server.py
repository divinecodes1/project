"""Teleop recorder HTTP API on the real Flask app with simulated hardware."""
import os
import sys
import time
import types

import pytest

if os.name == "nt" and "pwd" not in sys.modules:      # hardware.py needs the POSIX pwd module; the Pi has it
    sys.modules["pwd"] = types.ModuleType("pwd")

flask = pytest.importorskip("flask")

from picar_os import teleop_recorder  # noqa: E402
from picar_os.brain import Brain  # noqa: E402
from picar_os.camera import Camera  # noqa: E402
from picar_os.gps import GpsService, Mission  # noqa: E402
from picar_os.hardware import Hardware  # noqa: E402
from picar_os.server import create_app  # noqa: E402
from picar_os.settings import SettingsStore  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(teleop_recorder, "TELEOP_DIR", tmp_path)
    monkeypatch.setattr(teleop_recorder.TeleopRecorder.__init__, "__defaults__",
                        (None, None, tmp_path, time.monotonic, time.time))
    store = SettingsStore(tmp_path / "settings.json")
    hw = Hardware(simulate=True)
    cam = Camera(simulate=True)
    gps = GpsService(store, simulate=True)
    brain = Brain(hw, cam, store, gps=gps, mission=Mission())
    for part in (hw, gps, brain):
        part.start()
    app = create_app(brain)
    app.testing = True
    yield app.test_client(), brain, app
    if app.teleop.recording:
        app.teleop.stop("discard")
    for part in (brain, gps):
        part.stop()
    hw.close()


def test_record_erase_save_over_http(client, tmp_path):
    c, brain, app = client
    assert c.get("/api/teleop/status").get_json()["recording"] is False
    assert c.post("/api/teleop/start", json={"task": "  "}).status_code == 400
    brain.set_mode("avoid")
    r = c.post("/api/teleop/start", json={"task": "drive to the red box", "rate_hz": 20})
    assert r.status_code == 200 and r.get_json()["recording"]
    assert brain.mode.name == "manual"                       # recording switches the autopilot off
    assert c.post("/api/teleop/start", json={"task": "again"}).status_code == 409
    t0 = time.monotonic()
    while time.monotonic() - t0 < 1.0:                       # the phone joystick sends /api/drive
        c.post("/api/drive", json={"speed": 0.3, "steer": 0.2})
        time.sleep(0.05)
    st = c.get("/api/teleop/status").get_json()
    assert st["steps"] >= 10
    assert c.post("/api/teleop/erase", json={"seconds": 0.3}).get_json()["erased"] >= 1
    r = c.post("/api/teleop/stop", json={"result": "success"}).get_json()
    assert r["result"] == "success" and r["saved"] and not r["recording"]
    eps = c.get("/api/teleop/episodes").get_json()
    assert eps["success_per_task"] == {"drive to the red box": 1}
    steps_file = tmp_path / r["saved"] / "steps.jsonl"
    import json
    last = json.loads(steps_file.read_text().splitlines()[-1])
    assert last["joy_speed"] > 0 and last["gps"] is not None and last["ultrasonic_cm"] is not None
