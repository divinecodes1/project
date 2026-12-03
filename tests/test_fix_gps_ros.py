"""Regression tests: place matching, GPS/mission input validation, EKF predict, espeak argv."""
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from picar_os import system
from picar_os.fusion import MAX_SPEED_MPS, PoseEKF
from picar_os.gps import GpsService, Mission, Places
from picar_os.settings import Settings, SettingsStore


class PlacesFindTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.places = Places(Path(tmp.name) / "places.json")

    def test_short_name_does_not_match_inside_a_word(self):
        self.places.add("c", 1.0, 1.0)
        self.places.add("char", 2.0, 2.0)
        self.assertIsNone(self.places.find("charger"))
        self.places.add("Charger", 3.0, 3.0)
        self.assertEqual(self.places.find("charger")["name"], "Charger")

    def test_query_never_matches_a_longer_place_name(self):
        self.places.add("Home Depot", 1.0, 1.0)
        self.assertIsNone(self.places.find("home"))
        self.places.add("Home", 2.0, 2.0)
        self.assertEqual(self.places.find("home")["name"], "Home")
        self.assertEqual(self.places.find("  HOME  depot ")["name"], "Home Depot")   # exact, normalised

    def test_place_name_as_whole_words_in_query(self):
        self.places.add("Garage", 1.0, 1.0)
        self.assertEqual(self.places.find("the garage")["name"], "Garage")
        self.assertEqual(self.places.find("go to the garage, please")["name"], "Garage")
        self.assertIsNone(self.places.find("garages"))
        self.assertIsNone(self.places.find(""))

    def test_longest_place_name_wins(self):
        self.places.add("Park", 1.0, 1.0)
        self.places.add("Dog Park", 2.0, 2.0)
        self.assertEqual(self.places.find("drive to the dog park")["name"], "Dog Park")
        self.assertEqual(self.places.find("the park")["name"], "Park")

    def test_add_rejects_bad_coordinates(self):
        with self.assertRaises(ValueError):
            self.places.add("Nowhere", math.nan, 0.0)
        with self.assertRaises(ValueError):
            self.places.add("Nowhere", 0.0, 200.0)


class PhoneGpsValidationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = SettingsStore(Path(tmp.name) / "s.json")
        store.update({"gps_source": "phone"})
        self.gps = GpsService(store)

    def test_bad_optional_values_become_none(self):
        self.assertTrue(self.gps.update_from_phone(52.5, 13.4, "abc", math.inf, "fast", math.nan))
        f = self.gps.current()
        self.assertEqual((f.accuracy, f.alt, f.speed, f.course), (None, None, None, None))
        self.assertTrue(self.gps.update_from_phone(52.5, 13.4, math.nan, None, -1.0, 370.0))
        f = self.gps.current()
        self.assertIsNone(f.accuracy)
        self.assertIsNone(f.speed)                   # negative speed is invalid
        self.assertAlmostEqual(f.course, 10.0)

    def test_numeric_strings_are_coerced(self):
        self.gps.update_from_phone(52.5, 13.4, "7.5", "34", "0.3", "90")
        f = self.gps.current()
        self.assertEqual((f.accuracy, f.alt, f.speed, f.course), (7.5, 34.0, 0.3, 90.0))
        self.assertFalse(f.accuracy > 25)            # what NavigateMode does every tick

    def test_non_finite_coordinates_rejected(self):
        for lat, lon in ((math.nan, 13.4), (52.5, math.nan), (math.inf, 0.0), ("x", 0.0), (91.0, 0.0)):
            with self.assertRaises(ValueError, msg=(lat, lon)):
                self.gps.update_from_phone(lat, lon, 5.0)
        self.assertIsNone(self.gps.current())


class MissionValidationTests(unittest.TestCase):
    def test_add_validates(self):
        m = Mission()
        for lat, lon in ((math.nan, 0.0), (0.0, math.inf), (-91.0, 0.0), (0.0, 180.5), ("x", 1.0)):
            with self.assertRaises(ValueError, msg=(lat, lon)):
                m.add(lat, lon)
        m.add("1.5", 2, "A")
        self.assertEqual(m.current(), {"lat": 1.5, "lon": 2.0, "name": "A"})

    def test_set_validates_and_keeps_old_mission_on_error(self):
        m = Mission()
        m.set([{"lat": 1, "lon": 2}])
        for bad in ([{"lat": math.nan, "lon": 0}], [{"lat": 0, "lon": 0}, {"lat": 95, "lon": 0}],
                    [{"lon": 1}], ["not a dict"]):
            with self.assertRaises(ValueError, msg=bad):
                m.set(bad)
        self.assertEqual(m.to_dict()["waypoints"], [{"lat": 1.0, "lon": 2.0, "name": "Waypoint 1"}])


class FusionPredictTests(unittest.TestCase):
    def test_predict_with_plain_settings(self):
        ekf = PoseEKF(SimpleNamespace(s=Settings()))
        for _ in range(100):                          # 5 s at 100 %, straight
            ekf.predict(100, 0, 0.05)
        pose = ekf.pose()
        self.assertAlmostEqual(pose["speed"], MAX_SPEED_MPS, places=2)
        self.assertGreater(pose["y"], 1.5)            # heading 0 = north = +y
        self.assertAlmostEqual(pose["x"], 0.0, places=6)


class SpeakArgvTests(unittest.TestCase):
    def test_text_after_double_dash(self):
        with mock.patch.object(system.shutil, "which", return_value="/usr/bin/espeak"), \
                mock.patch.object(system.threading, "Thread") as thread:
            self.assertTrue(system.speak("-v evil --stdout"))
        target = thread.call_args.kwargs["target"]
        with mock.patch.object(system.subprocess, "run") as run:
            run.return_value.stdout = b""
            target()
        argv = run.call_args_list[0].args[0]
        self.assertEqual(argv[0], "espeak")
        self.assertEqual(argv[-2:], ["--", "-v evil --stdout"])


if __name__ == "__main__":
    unittest.main()
