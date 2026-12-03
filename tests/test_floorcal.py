"""Floor (grayscale) sensor calibration: sample checks, combining, thresholds and the web API."""
import time
import unittest
from unittest import mock

from picar_os.floorcal import CalibrationError, FloorCalibration, summarise

from test_picar_os import ApiTests, TmpStoreMixin

DEFAULTS = ([1000.0] * 3, [500.0] * 3)          # picarx line / cliff defaults


def reads(values, jitter=0, n=12):
    """n reads around `values`, +/- jitter."""
    return [[v + (jitter if k % 2 else -jitter) for v in values] for k in range(n)]


class FloorCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.cal = FloorCalibration()

    def plan(self, line=DEFAULTS[0], cliff=DEFAULTS[1]):
        return self.cal.plan(line, cliff)

    # ---- samples
    def test_summarise_median_and_spread(self):
        med, spread = summarise([[10, 20, 30], [12, 22, 34], [11, 21, 31]])
        self.assertEqual(med, [11, 21, 31])
        self.assertEqual(spread, [2, 2, 4])

    def test_no_readings_is_an_error(self):
        with self.assertRaises(CalibrationError):
            self.cal.add("floor", [])
        with self.assertRaises(CalibrationError):
            self.cal.add("floor", [[1, 2]])

    def test_unknown_kind(self):
        with self.assertRaises(CalibrationError):
            self.cal.add("ceiling", reads([500] * 3))

    def test_moving_car_is_rejected(self):
        with self.assertRaisesRegex(CalibrationError, "middle.*still"):
            self.cal.add("floor", [[700, 900, 1000], [700, 400, 1000], [700, 900, 1000]])
        self.assertEqual(self.cal.samples, {})

    def test_normal_sensor_noise_is_accepted(self):
        self.assertEqual(self.cal.add("floor", reads([671, 906, 1012], jitter=5)), [])

    def test_air_sample_near_a_surface_warns(self):
        w = self.cal.add("air", reads([4, 650, 4]))
        self.assertTrue(any("middle" in x and "10 cm" in x for x in w))

    def test_ground_sample_reading_air_warns(self):
        w = self.cal.add("floor", reads([4, 900, 1000]))
        self.assertTrue(any("left" in x and "flat" in x for x in w))

    def test_saturated_sensor_warns(self):
        self.assertTrue(self.cal.add("floor", reads([4095, 900, 1000])))

    def test_ground_samples_keep_darkest_and_air_keeps_brightest(self):
        self.cal.add("floor", reads([743, 1022, 1066]))
        self.cal.add("floor", reads([671, 1100, 1013]))
        self.cal.add("air", reads([4, 4, 4]))
        self.cal.add("air", reads([6, 2, 9]))
        self.assertEqual(self.cal.values("floor"), [671, 1022, 1013])
        self.assertEqual(self.cal.values("air"), [6, 4, 9])
        self.assertEqual(self.cal.samples["floor"]["n"], 2)

    def test_clear_one_or_all(self):
        self.cal.add("floor", reads([700] * 3))
        self.cal.add("air", reads([4] * 3))
        self.cal.clear("air")
        self.assertEqual(list(self.cal.samples), ["floor"])
        self.cal.clear()
        self.assertEqual(self.cal.samples, {})
        with self.assertRaises(CalibrationError):
            self.cal.clear("ceiling")

    # ---- edge threshold
    def test_real_car_floor_rug_air(self):
        """The values measured on the real car on 2026-12-03."""
        self.cal.add("floor", reads([743, 1022, 1066]))
        self.cal.add("dark", reads([363, 546, 457]))
        self.cal.add("air", reads([4, 4, 4]))
        p = self.plan()
        self.assertEqual(p["cliff"], [184, 275, 230])
        self.assertIsNone(p["line"])
        self.assertEqual(p["warnings"], [])

    def test_floor_only_edge_threshold_flags_the_rug(self):
        """Without the Dark sample the rug would read as an edge: say so."""
        self.cal.add("floor", reads([743, 1022, 1066]))
        self.cal.add("air", reads([4, 4, 4]))
        self.assertEqual(self.plan()["cliff"], [374, 513, 535])
        self.cal.samples.pop("air")
        self.cal.add("dark", reads([363, 546, 457]))
        self.cal.add("air", reads([4, 4, 4]))
        self.assertEqual(self.plan()["cliff"], [184, 275, 230])

    def test_saved_edge_threshold_that_catches_the_floor_warns(self):
        """Saving only the line threshold while the default edge threshold sees the rug as an edge."""
        self.cal.add("floor", reads([800, 900, 900]))
        self.cal.add("line", reads([200, 200, 200]))
        self.cal.add("dark", reads([363, 546, 457]))
        p = self.plan()
        self.assertEqual(p["line"], [500, 550, 550])
        self.assertTrue(any("EDGE" in w and "left" in w for w in p["warnings"]))
        self.assertTrue(any("tape" in w for w in p["warnings"]))     # rug darker than the line threshold
        self.assertIn("edge: take an Air sample (car held up) to calibrate the edge guard", p["skipped"])

    def test_ground_like_air_is_refused(self):
        self.cal.add("dark", reads([90, 900, 900]))
        self.cal.add("air", reads([60, 4, 4]))
        with self.assertRaisesRegex(CalibrationError, "left.*thin air"):
            self.plan()

    def test_air_only(self):
        self.cal.add("air", reads([4, 6, 5]))
        p = self.plan()
        self.assertEqual(p["cliff"], [64, 66, 65])
        self.assertTrue(p["warnings"])

    def test_line_tape_is_not_used_as_ground_when_floor_is_known(self):
        self.cal.add("floor", reads([3000] * 3))
        self.cal.add("line", reads([400] * 3))
        self.cal.add("air", reads([50] * 3))
        p = self.plan()
        self.assertEqual(p["line"], [1700] * 3)
        self.assertEqual(p["cliff"], [1525] * 3)

    def test_line_used_as_ground_if_nothing_else(self):
        self.cal.add("line", reads([400] * 3))
        self.cal.add("air", reads([50] * 3))
        p = self.plan()
        self.assertEqual(p["cliff"], [225] * 3)
        self.assertIsNone(p["line"])

    # ---- line threshold
    def test_narrow_tape_under_one_sensor_names_it(self):
        self.cal.add("floor", reads([1000, 1000, 1000]))
        self.cal.add("line", reads([980, 300, 990]))            # tape only under the middle sensor
        with self.assertRaisesRegex(CalibrationError, "left.*tap Line again"):
            self.plan()

    def test_narrow_tape_under_each_sensor_in_turn(self):
        self.cal.add("floor", reads([1000, 1000, 1000]))
        for tape in ([300, 990, 990], [990, 320, 990], [990, 990, 310]):
            self.cal.add("line", reads(tape))
        self.assertEqual(self.plan()["line"], [650, 660, 655])

    def test_tape_brighter_than_floor(self):
        self.cal.add("floor", reads([400] * 3))
        self.cal.add("line", reads([900] * 3))
        with self.assertRaisesRegex(CalibrationError, "brighter"):
            self.plan()

    def test_missing_partner_samples_are_explained(self):
        with self.assertRaisesRegex(CalibrationError, "Nothing to save"):
            self.plan()
        self.cal.add("floor", reads([800] * 3))
        with self.assertRaisesRegex(CalibrationError, "Line sample.*Dark \\+ Air"):
            self.plan()
        self.cal.clear()
        self.cal.add("line", reads([200] * 3))
        self.cal.add("air", reads([4] * 3))
        self.assertIn("line: take a Floor sample too", self.plan()["skipped"])


class FloorCalibrationApiTests(TmpStoreMixin, unittest.TestCase):
    """The web UI's calls, against simulated hardware."""

    setUp = ApiTests.setUp

    def cal(self, action, **kw):
        return self.client.post("/api/calibration/grayscale", json={"action": action, **kw})

    def sample(self, kind, values):
        self.hw.gray = list(values)
        return self.cal("sample_" + kind)

    def test_full_flow_save_and_undo(self):
        self.brain.set_mode("avoid")
        r = self.sample("floor", [743, 1022, 1066])
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.brain.mode.name, "calibrate")          # sampling stops the car
        self.sample("dark", [363, 546, 457])
        self.sample("air", [4, 4, 4])
        r = self.cal("save").get_json()
        self.assertEqual(r["saved"], ["cliff"])
        self.assertEqual(r["cliff_reference"], [184, 275, 230])
        self.assertEqual(self.hw.cliff_reference, [184, 275, 230])
        self.assertTrue(self.client.get("/api/calibration").get_json()["can_undo"])
        r = self.cal("undo").get_json()
        self.assertEqual(r["cliff_reference"], [500, 500, 500])
        self.assertEqual(self.cal("undo").status_code, 400)

    def test_samples_reported_with_count_and_time(self):
        self.sample("floor", [700, 900, 1000])
        self.sample("floor", [650, 950, 1000])
        s = self.client.get("/api/calibration").get_json()["samples"]["floor"]
        self.assertEqual(s["values"], [650, 900, 1000])
        self.assertEqual(s["n"], 2)
        self.assertLess(abs(s["t"] - time.time()), 60)
        self.cal("clear", kind="floor")
        self.assertEqual(self.client.get("/api/calibration").get_json()["samples"], {})

    def test_sampling_with_the_car_moving_is_refused(self):
        seq = iter([[700, 900, 1000], [700, 300, 1000]] * 10)
        with mock.patch.object(self.hw, "grayscale", side_effect=lambda: next(seq)):
            r = self.cal("sample_floor")
        self.assertEqual(r.status_code, 400)
        self.assertIn("still", r.get_json()["error"])

    def test_sensor_failure_is_reported(self):
        with mock.patch.object(self.hw, "grayscale", side_effect=OSError(121, "Remote I/O error")):
            r = self.cal("sample_air")
        self.assertEqual(r.status_code, 503)
        self.assertIn("not responding", r.get_json()["error"])

    def test_sampling_under_estop_works(self):
        self.brain.estop = True
        self.assertEqual(self.sample("air", [4, 4, 4]).status_code, 200)

    def test_air_warning_returned(self):
        r = self.sample("air", [700, 900, 1000]).get_json()
        self.assertTrue(r["warnings"])

    def test_bad_samples_save_nothing(self):
        self.sample("floor", [1000, 1000, 1000])
        self.sample("line", [980, 300, 990])
        self.sample("air", [4, 4, 4])
        r = self.cal("save")
        self.assertEqual(r.status_code, 400)
        self.assertEqual(self.hw.cliff_reference, [500, 500, 500])   # all-or-nothing
        self.assertEqual(self.hw.line_reference, [1000, 1000, 1000])

    def test_failed_write_keeps_old_thresholds(self):
        self.sample("floor", [3000] * 3)
        self.sample("line", [400] * 3)
        self.sample("air", [50] * 3)
        real = self.hw.set_cliff_reference
        calls = []

        def flaky(ref):
            calls.append(ref)
            if len(calls) == 1:
                raise OSError("read-only file system")
            real(ref)
        with mock.patch.object(self.hw, "set_cliff_reference", side_effect=flaky):
            r = self.cal("save")
        self.assertEqual(r.status_code, 500)
        self.assertEqual(self.hw.line_reference, [1000, 1000, 1000])
        self.assertEqual(self.hw.cliff_reference, [500, 500, 500])

    def test_unknown_actions(self):
        self.assertEqual(self.cal("sample_ceiling").status_code, 400)
        self.assertEqual(self.cal("explode").status_code, 400)
        self.assertEqual(self.cal("clear", kind="ceiling").status_code, 400)

if __name__ == "__main__":
    unittest.main()
