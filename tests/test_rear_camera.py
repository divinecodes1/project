"""Rear camera (OV5647) support: camera selection by sensor, on-demand streaming,
fixed white balance, and the ?cam=rear endpoints. Hardware-free."""
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from picar_os import camera as camera_mod, system   # noqa: E402
from picar_os.brain import Brain                     # noqa: E402
from picar_os.camera import Camera, pick_index       # noqa: E402
from picar_os.server import create_app               # noqa: E402
from test_picar_os import FakeHardware, FakePerception, TmpStoreMixin   # noqa: E402

INFOS = [{"Model": "imx500", "Num": 0}, {"Model": "ov5647", "Num": 1}]


class FakePicam:
    def __init__(self):
        self.started = False
        self.starts = 0
        self.captures = 0
        self.controls = []

    def start(self):
        self.started, self.starts = True, self.starts + 1

    def stop(self):
        self.started = False

    def close(self):
        pass

    def set_controls(self, c):
        self.controls.append(dict(c))

    def capture_array(self, _name):
        assert self.started, "captured while stopped"
        self.captures += 1
        time.sleep(0.01)
        return np.full((48, 64, 3), 100, np.uint8)


class FakeOpenCamera(Camera):
    """Camera whose _open uses a fake Picamera2 (mirrors the real _open's on_demand handling)."""

    def _open(self):
        self._picam = FakePicam()
        if not self.on_demand:
            self._start_stream()


class PickIndexTests(unittest.TestCase):
    def test_picks_by_sensor_model_not_order(self):
        self.assertEqual(pick_index(INFOS, "imx500"), 0)
        self.assertEqual(pick_index(INFOS, "ov5647"), 1)
        self.assertEqual(pick_index(list(reversed(INFOS)), "imx500"), 0)   # "Num" wins, not list position
        self.assertEqual(pick_index(INFOS, "OV5647"), 1)
        self.assertIsNone(pick_index(INFOS, "imx708"))
        self.assertEqual(pick_index(INFOS, None), 0)
        self.assertIsNone(pick_index([], None))


class OnDemandTests(unittest.TestCase):
    def make(self, **kw):
        cam = FakeOpenCamera(width=64, height=48, name="rear", on_demand=True, **kw)
        cam.start()
        self.addCleanup(cam.stop)
        deadline = time.monotonic() + 2
        while not cam.available and time.monotonic() < deadline:
            time.sleep(0.01)
        return cam

    def test_idle_rear_camera_does_not_stream(self):
        cam = self.make()
        time.sleep(0.3)
        self.assertFalse(cam._picam.started)
        self.assertEqual(cam._picam.captures, 0)
        self.assertFalse(cam.status()["streaming"])

    def test_snapshot_starts_it_and_it_stops_when_idle(self):
        with mock.patch.object(camera_mod, "IDLE_STOP_S", 0.4):
            cam = self.make()
            frame = cam.snapshot()
            self.assertIsNotNone(frame)
            self.assertTrue(cam._picam.started)
            self.assertGreaterEqual(cam._picam.captures, 6)    # waited for settled frames after start
            time.sleep(0.8)
            self.assertFalse(cam._picam.started)

    def test_viewer_keeps_it_running(self):
        with mock.patch.object(camera_mod, "IDLE_STOP_S", 0.2):
            cam = self.make()
            gen = cam.mjpeg()
            chunk = next(gen)
            self.assertTrue(chunk.startswith(b"--frame"))
            time.sleep(0.5)
            self.assertTrue(cam._picam.started)
            gen.close()                                        # viewer leaves
            time.sleep(0.6)
            self.assertFalse(cam._picam.started)

    def test_fixed_white_balance_follows_settings(self):
        gains = {"v": (1.6, 1.6)}
        cam = self.make(wb_fn=lambda: gains["v"])
        cam.snapshot()
        self.assertIn({"AwbEnable": False, "ColourGains": (1.6, 1.6)}, cam._picam.controls)
        gains["v"] = None                                      # switched to auto in the app
        cam.snapshot()
        time.sleep(0.1)
        self.assertIn({"AwbEnable": True}, cam._picam.controls)

    def test_front_camera_streams_continuously(self):
        cam = FakeOpenCamera(width=64, height=48)
        cam.start()
        self.addCleanup(cam.stop)
        time.sleep(0.3)
        self.assertTrue(cam._picam.started)
        self.assertGreater(cam._picam.captures, 0)


class RearApiTests(TmpStoreMixin, unittest.TestCase):
    def setUp(self):
        self.store = self.make_store()
        self.brain = Brain(FakeHardware(), Camera(simulate=True), self.store, FakePerception())
        self.brain.tick(time.monotonic())
        self.rear = Camera(simulate=True, name="rear", on_demand=True)
        self.rear._frame = np.zeros((48, 64, 3), np.uint8)

    def test_rear_endpoints(self):
        client = create_app(self.brain, rear=self.rear).test_client()
        self.assertTrue(client.get("/api/info").get_json()["features"]["rear_camera"])
        self.assertIn("rear_camera", client.get("/api/state").get_json())
        r = client.get("/snapshot.jpg?cam=rear")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.data[:2], b"\xff\xd8")
        self.assertEqual(client.get("/snapshot.jpg?cam=side").status_code, 404)
        with mock.patch.object(system, "PHOTO_DIR", Path(self.tmp.name) / "photos"):
            r = client.post("/api/photo", json={"cam": "rear"})
            self.assertEqual(r.status_code, 200, r.get_json())

    def test_without_rear_camera(self):
        client = create_app(self.brain).test_client()
        self.assertFalse(client.get("/api/info").get_json()["features"]["rear_camera"])
        self.assertEqual(client.get("/snapshot.jpg?cam=rear").status_code, 404)
        self.assertEqual(client.post("/api/photo", json={"cam": "rear"}).status_code, 404)
        self.assertEqual(client.get("/snapshot.jpg").status_code, 200)       # front still default

    def test_rear_settings_are_validated(self):
        new = self.store.update({"rear_red_gain": 9, "rear_blue_gain": "0.1", "rear_mirror": "false"})
        self.assertEqual(new["rear_red_gain"], 4.0)
        self.assertEqual(new["rear_blue_gain"], 0.5)
        self.assertFalse(new["rear_mirror"])


if __name__ == "__main__":
    unittest.main()
