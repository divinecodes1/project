"""Regression tests for the brain.py safety fixes. Run with:  python3 -m unittest discover tests"""
import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_picar_os import FakeHardware, FakePerception, TmpStoreMixin  # noqa: E402

from picar_os.brain import Brain  # noqa: E402
from picar_os.camera import Camera  # noqa: E402
from picar_os.perception import Detection  # noqa: E402


class SonarDeadHardware(FakeHardware):
    sonar_ok = False


class UnhealthyPerception(FakePerception):
    detector_healthy = False


class BrainFixTests(TmpStoreMixin, unittest.TestCase):
    def make_brain(self, hw=None, perc=None):
        self.hw = hw or FakeHardware()
        self.store = self.make_store()
        self.perc = perc or FakePerception()
        self.brain = Brain(self.hw, Camera(simulate=True), self.store, perception=self.perc)
        return self.brain

    def setUp(self):
        self.make_brain()

    # ------------------------------------------------- 1. hard collision stop
    def assert_hard_stop(self, mode):
        self.hw.dist = 8                       # close, but not approaching: TTC brake can't fire
        if mode == "calibrate":
            self.brain.motor_test(2.0)
        else:
            self.brain.set_mode(mode)
        t = time.monotonic()
        for i in range(3):
            self.brain.tick(t + i * 0.05)
        self.assertLess(abs(self.brain.closing_speed), 5)
        self.assertEqual(self.hw.commands[-1][0], 0, mode)
        self.assertEqual(self.brain.telemetry["intervention"]["layer"], "collision")

    def test_hard_stop_line_follow(self):
        self.hw.gray = [2000, 200, 2000]       # centre sensor on the line -> drives forward
        self.assert_hard_stop("line")

    def test_hard_stop_lane_keep(self):
        from picar_os.perception import Lane
        self.perc.lane = Lane(0.0, 0, 1.0)
        self.assert_hard_stop("lane")

    def test_hard_stop_calibrate_motor_test(self):
        self.assert_hard_stop("calibrate")

    def test_lane_keep_drives_when_clear(self):
        from picar_os.perception import Lane
        self.perc.lane = Lane(0.0, 0, 1.0)
        self.brain.set_mode("lane")
        self.brain.tick(time.monotonic())
        self.assertGreater(self.hw.commands[-1][0], 0)

    # ------------------------------------------------ 2. E-stop on mode change
    def test_set_mode_refused_under_estop_even_with_force(self):
        self.brain.set_estop(True)
        self.assertEqual(self.brain.mode.name, "manual")
        for name in ("avoid", "line", "navigate", "agent", "vla"):
            with self.assertRaises(RuntimeError):
                self.brain.set_mode(name)
            with self.assertRaises(RuntimeError):
                self.brain.set_mode(name, force=True)
            self.assertEqual(self.brain.mode.name, "manual")
        for name in ("charge", "calibrate", "manual"):     # safe modes still allowed
            self.brain.set_mode(name)
            self.assertEqual(self.brain.mode.name, name)

    def test_scout_like_flow_cannot_start_under_estop(self):
        self.brain.set_estop(True)
        with self.assertRaises(RuntimeError):
            self.brain.set_mode("avoid")
        self.brain.set_estop(False)                  # release: the car must stay put
        self.brain.tick(time.monotonic())
        self.assertEqual(self.brain.mode.name, "manual")
        self.assertEqual(self.hw.commands[-1][0], 0)
        self.brain.set_mode("avoid")                 # allowed again after release
        self.assertEqual(self.brain.mode.name, "avoid")

    def test_return_home_not_started_under_estop(self):
        self.brain.estop = True
        self.assertFalse(self.brain._start_return_home())
        with self.assertRaises(RuntimeError):
            self.brain.return_home()

    # ------------------------------------------------------------ 3. motor test
    def test_motor_test_capped_and_refused_under_estop(self):
        self.brain.motor_test(10)
        until = self.brain.modes["calibrate"].motor_test_until
        self.assertLessEqual(until - time.monotonic(), 2.01)
        self.brain.set_estop(True)
        with self.assertRaises(RuntimeError):
            self.brain.motor_test(1)

    # ---------------------------------------------------------- 4. sonar fault
    def test_sonar_fault_blocks_autopilot_and_caps_manual(self):
        b = self.make_brain(hw=SonarDeadHardware())
        b.set_mode("avoid")
        t = time.monotonic()
        b.tick(t)
        self.assertEqual(self.hw.commands[-1][0], 0)
        self.assertEqual(b.telemetry["intervention"]["layer"], "sensor")
        self.assertIn("ultrasonic", b.telemetry["intervention"]["reason"])
        self.assertFalse(b.telemetry["sonar_ok"])
        b.tick(t + 0.05)
        warns = [e for e in b.events if "Ultrasonic sensor not responding" in e["text"]]
        self.assertEqual(len(warns), 1)
        self.assertEqual(warns[0]["level"], "warn")

        b.set_mode("manual")
        b.manual_drive(1.0, 0)                       # max_speed 50 -> capped
        b.tick(time.monotonic())
        self.assertEqual(self.hw.commands[-1][0], 30)
        self.assertEqual(b.telemetry["intervention"]["layer"], "sensor")
        b.manual_drive(-1.0, 0)                      # reversing is not limited by this layer
        b.tick(time.monotonic())
        self.assertLess(self.hw.commands[-1][0], -30)

        self.hw.sonar_ok = True                      # recovers
        b.manual_drive(1.0, 0)
        b.tick(time.monotonic())
        self.assertEqual(self.hw.commands[-1][0], self.store.s.max_speed)
        self.assertTrue(b.telemetry["sonar_ok"])
        self.assertTrue(any("working again" in e["text"] for e in b.events))

    def test_sonar_ok_in_telemetry_by_default(self):
        self.brain.tick(time.monotonic())
        self.assertTrue(self.brain.telemetry["sonar_ok"])

    # ------------------------------------------------------ 5. detector health
    def test_unhealthy_detector_caps_autopilot_speed(self):
        b = self.make_brain(perc=UnhealthyPerception())
        b.set_mode("avoid")                          # auto_speed 30
        b.tick(time.monotonic())
        self.assertEqual(self.hw.commands[-1][0], 20)
        self.assertEqual(b.telemetry["intervention"]["layer"], "traffic")
        self.assertIn("detector", b.telemetry["intervention"]["reason"])

    def test_unhealthy_detector_ignored_without_traffic_rules_or_in_manual(self):
        b = self.make_brain(perc=UnhealthyPerception())
        self.store.update({"traffic_rules": False})
        b.set_mode("avoid")
        b.tick(time.monotonic())
        self.assertEqual(self.hw.commands[-1][0], self.store.s.auto_speed)
        b.set_mode("manual")
        b.manual_drive(1.0, 0)
        b.tick(time.monotonic())
        self.assertEqual(self.hw.commands[-1][0], self.store.s.max_speed)

    # ------------------------------------------------------ 6. pedestrian spam
    def test_pedestrian_event_once_per_encounter(self):
        self.perc.objects = [Detection("person", 0.8, (0.3, 0.1, 0.7, 0.9))]
        self.brain.set_mode("avoid")
        t = time.monotonic()

        def count():
            return sum(1 for e in self.brain.events if e["text"].startswith("Pedestrian ahead"))

        for i in range(40):
            self.brain.tick(t + i * 0.05)
            self.assertEqual(self.hw.commands[-1][0], 0)
        self.assertEqual(count(), 1)
        self.perc.objects = []                       # person leaves for > 1 s
        self.brain.tick(t + 2.0)
        self.brain.tick(t + 3.5)
        self.perc.objects = [Detection("person", 0.8, (0.3, 0.1, 0.7, 0.9))]
        self.brain.tick(t + 3.55)
        self.assertEqual(self.hw.commands[-1][0], 0)
        self.assertEqual(count(), 2)

    # ------------------------------------------- 7. no stale command after E-stop
    def test_drive_happens_under_brain_lock(self):
        held = []
        orig = self.hw.drive

        def drive(speed, steer):
            # the brain lock is an RLock owned by this thread while ticking
            held.append(self.brain.lock._is_owned())
            orig(speed, steer)

        self.hw.drive = drive
        self.brain.manual_drive(1.0, 0)
        self.brain.tick(time.monotonic())
        self.assertEqual(held, [True])

    # ----------------------------------------------- 8. blind reverse back-offs
    def test_edge_backoff_is_slow(self):
        self.store.update({"auto_speed": 60})
        self.hw.cliff = True
        self.brain.manual_drive(1.0, 0)
        t = time.monotonic()
        self.brain.tick(t)
        self.brain.tick(t + 0.05)
        self.assertEqual(self.hw.commands[-1][0], -25)

    def test_stuck_backoff_is_slow(self):
        self.store.update({"auto_speed": 60})
        self.brain.set_mode("avoid")
        self.perc.scene_static = lambda window: True
        t = time.monotonic()
        self.brain.tick(t)
        self.brain.tick(t + 2.1)
        self.assertEqual(self.hw.commands[-1][0], -25)
        self.assertEqual(self.brain.telemetry["intervention"]["layer"], "stuck")


if __name__ == "__main__":
    unittest.main()
