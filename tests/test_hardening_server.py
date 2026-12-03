"""Hardening tests for the server-security area: request validation (bad types -> 400, never
500 or a NaN reaching the motors), security headers, body size limit, power in simulation,
atomic settings/secrets writes and the system helpers.

Hardware-free: simulated hardware + Flask test client.
"""
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from picar_os import secrets, system                          # noqa: E402
from picar_os.brain import Brain                              # noqa: E402
from picar_os.camera import Camera                            # noqa: E402
from picar_os.gps import GpsService, Mission, Places          # noqa: E402
from picar_os.server import create_app                        # noqa: E402
from picar_os.settings import SettingsStore                   # noqa: E402

from test_picar_os import FakeHardware, FakePerception, TmpStoreMixin  # noqa: E402

JSON = "application/json"


class ServerBase(TmpStoreMixin, unittest.TestCase):
    def setUp(self):
        self.store = self.make_store(gps_source="phone")
        self.hw = FakeHardware()
        self.gps = GpsService(self.store)
        self.mission = Mission()
        self.places = Places(Path(self.tmp.name) / "places.json")
        self.brain = Brain(self.hw, Camera(simulate=True), self.store, FakePerception(), self.gps, self.mission,
                           mock.Mock())
        self.brain.tick(time.monotonic())
        self.app = create_app(self.brain, places=self.places)
        self.client = self.app.test_client()

    def raw(self, path, text):
        """POST a raw JSON text (Python's parser accepts NaN / Infinity literals)."""
        return self.client.post(path, data=text, content_type=JSON)


class DriveValidationTests(ServerBase):
    def test_nan_speed_is_rejected_not_full_throttle(self):
        # max(-1, min(1, nan)) == 1.0: NaN used to become full forward speed
        for text in ('{"speed": NaN, "steer": 0}', '{"speed": Infinity}', '{"speed": 0, "steer": NaN}',
                     '{"speed": "fast"}', '{"speed": [1]}', '{"speed": true}'):
            with self.subTest(body=text):
                r = self.raw("/api/drive", text)
                self.assertEqual(r.status_code, 400, r.get_data(as_text=True))
                self.assertEqual(self.brain.manual_speed, 0)

    def test_missing_or_null_values_mean_stop(self):
        self.assertEqual(self.client.post("/api/drive", json={"speed": 0.5, "steer": 0.2}).status_code, 200)
        self.assertGreater(self.brain.manual_speed, 0)
        self.assertEqual(self.client.post("/api/drive", json={"speed": None, "steer": None}).status_code, 200)
        self.assertEqual(self.brain.manual_speed, 0)

    def test_look_rejects_bad_numbers(self):
        self.assertEqual(self.raw("/api/look", '{"pan": NaN, "tilt": 0}').status_code, 400)
        self.assertEqual(self.client.post("/api/look", json={"pan": {}, "tilt": 0}).status_code, 400)
        self.assertEqual(self.client.post("/api/look", json={"pan": 10, "tilt": None}).status_code, 200)

    def test_compass_bad_types_are_400(self):
        self.assertEqual(self.client.post("/api/compass", json={"heading": None}).status_code, 200)
        self.assertEqual(self.client.post("/api/compass", json={"heading": "north"}).status_code, 400)
        self.assertEqual(self.raw("/api/compass", '{"heading": NaN}').status_code, 400)

    def test_mode_with_unhashable_name_is_400(self):
        self.assertEqual(self.client.post("/api/mode", json={"mode": ["manual"]}).status_code, 400)


class FlagTests(ServerBase):
    def test_estop_string_false_releases_and_garbage_stops(self):
        self.client.post("/api/estop", json={"on": True})
        self.assertTrue(self.brain.estop)
        self.client.post("/api/estop", json={"on": "false"})
        self.assertFalse(self.brain.estop)
        self.client.post("/api/estop", json={"on": "maybe"})      # unreadable -> safe side
        self.assertTrue(self.brain.estop)

    def test_sim_charger_string_false(self):
        r = self.client.post("/api/battery/sim_charger", json={"on": "false"})
        self.assertEqual(r.status_code, 200)
        self.assertFalse(r.get_json()["sim_charger"])


class EndpointValidationTests(ServerBase):
    def test_mission_set_needs_a_list(self):
        for wps in (5, {"lat": 1, "lon": 2}, None):
            with self.subTest(wps=wps):
                r = self.client.post("/api/mission", json={"action": "set", "waypoints": wps})
                self.assertEqual(r.status_code, 400)

    def test_calibration_servo_validates_before_moving(self):
        r = self.client.post("/api/calibration/servo", json={"servo": "wheel", "offset": 3})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(self.raw("/api/calibration/servo", '{"servo": "steer", "offset": NaN}').status_code, 400)
        self.assertEqual(self.brain.mode.name, "manual")           # a rejected request changes nothing
        r = self.client.post("/api/calibration/servo", json={"servo": "steer", "offset": 2, "save": "false"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.brain.mode.name, "calibrate")

    def test_calibration_motor_bad_values_are_400(self):
        for b in ({"motor": None, "value": 1}, {"motor": 1, "value": "x"}, {"motor": 1, "value": 1.5},
                  {"motor": 1e400, "value": 1}):
            with self.subTest(body=b):
                self.assertEqual(self.client.post("/api/calibration/motor", json=b).status_code, 400)

    def test_motor_test_bad_seconds(self):
        with mock.patch.object(self.brain, "motor_test") as mt:
            self.assertEqual(self.client.post("/api/calibration/motor_test", json={"seconds": "x"}).status_code, 400)
            self.assertEqual(self.raw("/api/calibration/motor_test", '{"seconds": Infinity}').status_code, 400)
            mt.assert_not_called()

    def test_teleop_bad_numbers_are_400_not_500(self):
        with mock.patch.object(self.app.teleop, "start") as start:
            self.assertEqual(self.raw("/api/teleop/start", '{"task": "t", "image_width": Infinity}').status_code, 400)
            self.assertEqual(self.client.post("/api/teleop/start", json={"task": "t", "rate_hz": []}).status_code,
                             400)
            start.assert_not_called()
        self.assertEqual(self.client.post("/api/teleop/erase", json={"seconds": None}).status_code, 200)
        self.assertEqual(self.client.post("/api/teleop/erase", json={"seconds": {}}).status_code, 400)


class SecurityTests(ServerBase):
    def test_security_headers(self):
        r = self.client.get("/api/info")
        self.assertEqual(r.headers["X-Frame-Options"], "SAMEORIGIN")
        self.assertEqual(r.headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(r.headers["Cache-Control"], "no-store")

    def test_huge_body_is_413(self):
        r = self.client.post("/api/drive", data='{"speed": 0, "x": "' + "a" * (2 << 20) + '"}', content_type=JSON)
        self.assertEqual(r.status_code, 413)

    def test_power_refused_in_simulation(self):
        with mock.patch.object(system, "power") as power:
            r = self.client.post("/api/power", json={"action": "reboot"})
        self.assertEqual(r.status_code, 409)
        power.assert_not_called()
        self.assertFalse(self.brain.estop)

    def test_photo_backslash_name_404(self):
        self.assertEqual(self.client.get("/photos/..\\secret.jpg").status_code, 404)


# ======================================================================= settings
class SettingsHardeningTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "settings.json"
        self.store = SettingsStore(self.path)

    def test_text_settings_reject_non_strings_and_huge_values(self):
        self.store.update({"azure_voice": ["x"], "rg_target_station": None, "azure_openai_deployment": "a" * 5000})
        self.assertEqual(self.store.s.azure_voice, "en-US-GuyNeural")
        self.assertEqual(self.store.s.rg_target_station, "station_b")
        self.assertEqual(self.store.s.azure_openai_deployment, "")
        self.store.update({"azure_openai_deployment": "picar-vla"})
        self.assertEqual(self.store.s.azure_openai_deployment, "picar-vla")

    def test_save_is_atomic_and_leaves_no_temp_file(self):
        self.store.update({"max_speed": 33})
        self.assertEqual(json.loads(self.path.read_text())["max_speed"], 33)
        self.assertFalse(self.path.with_suffix(".tmp").exists())

    def test_failed_write_keeps_old_file_and_applies_in_memory(self):
        self.store.update({"max_speed": 33})
        with mock.patch("picar_os.settings.os.replace", side_effect=OSError("read-only file system")):
            self.store.update({"max_speed": 10})                   # does not raise
        self.assertEqual(self.store.s.max_speed, 10)               # safety-relevant change is live
        self.assertEqual(json.loads(self.path.read_text())["max_speed"], 33)   # old file intact
        self.assertFalse(self.path.with_suffix(".tmp").exists())


# ======================================================================= secrets
class SecretsHardeningTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "secrets.json"
        p = mock.patch.object(secrets, "SECRETS_PATH", self.path)
        p.start()
        self.addCleanup(p.stop)
        env = mock.patch.dict(os.environ, {v: "" for v in secrets.ENV.values()})
        env.start()
        self.addCleanup(env.stop)

    def test_corrupt_file_reads_as_empty(self):
        self.path.write_bytes(b"\xff\xfe{not json")
        self.assertIsNone(secrets.get("azure_ai_key"))
        self.path.write_text("")                                    # truncated by a power cut
        self.assertIsNone(secrets.get("azure_ai_key"))

    def test_failed_write_keeps_the_old_secrets(self):
        secrets.set_many({"azure_ai_key": "k" * 32})
        with mock.patch("picar_os.secrets.json.dump", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                secrets.set_many({"azure_maps_key": "m" * 32})
        self.assertEqual(secrets.get("azure_ai_key"), "k" * 32)     # not truncated
        self.assertEqual([p.name for p in self.path.parent.iterdir()], ["secrets.json"])

    def test_merge_and_remove(self):
        secrets.set_many({"azure_ai_key": " " + "k" * 32 + " ", "azure_maps_key": "m" * 32})
        secrets.set_many({"azure_maps_key": None})
        self.assertEqual(secrets.get("azure_ai_key"), "k" * 32)
        self.assertIsNone(secrets.get("azure_maps_key"))


# ======================================================================= system
class SystemHardeningTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        p = mock.patch.object(system, "PHOTO_DIR", Path(self.tmp.name) / "photos")
        p.start()
        self.addCleanup(p.stop)

    def test_photos_in_the_same_second_do_not_overwrite(self):
        with mock.patch("picar_os.system.datetime") as dt:
            dt.now.return_value.strftime.return_value = "20260101-120000"
            a, b = system.save_photo(b"one"), system.save_photo(b"two")
        self.assertNotEqual(a, b)
        self.assertEqual((system.PHOTO_DIR / a).read_bytes(), b"one")
        self.assertEqual((system.PHOTO_DIR / b).read_bytes(), b"two")
        self.assertEqual(sorted(system.list_photos()), sorted([a, b]))

    def test_info_survives_garbled_proc_files(self):
        with mock.patch.object(system, "_read", return_value="garbage"):
            info = system.info()
        self.assertIsNone(info["cpu_temp"])
        self.assertIsNone(info["uptime_s"])
        self.assertIsNone(info["load"])

    def test_power_failure_is_logged_not_raised(self):
        done = []
        with mock.patch.object(system.time, "sleep"), \
                mock.patch.object(system.subprocess, "run", side_effect=FileNotFoundError("sudo")), \
                mock.patch.object(system.threading, "Thread") as thread, \
                self.assertLogs("picar_os.system", "ERROR"):
            system.power("reboot")
            target = thread.call_args.kwargs["target"]
            target()                                              # runs inline, must not raise
            done.append(True)
        self.assertTrue(done)


if __name__ == "__main__":
    unittest.main()
