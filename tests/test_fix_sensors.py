"""Regression tests for the sensor / mode fixes (sonar health, detector health,
thread-safe scene_static, explore turn abort, calibrate motor test, mirrored follow).

Hardware-free: uses simulation plus fake px / camera objects only."""
import sys
import threading
import time
import unittest
from types import SimpleNamespace

import numpy as np

from picar_os.camera import Camera
from picar_os.hardware import Hardware
from picar_os.modes import (CalibrateMode, FollowMode, NavigateMode, ObstacleAvoidMode, Sensors,
                            stopping_distance)
from picar_os.perception import Perception
from picar_os.settings import Settings
from picar_os.vision import Target


def sensors(now, distance=None, target=None):
    return Sensors(now=now, distance=distance, grayscale=[1500] * 3, line=[0, 0, 0], cliff=False,
                   target=target)


def wait_for(pred, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.02)
    return pred()


# --------------------------------------------------------------------------
class FakeUltrasonic:
    def __init__(self):
        self.fail = True
        self.value = 50.0

    def read(self, times=1):
        if self.fail:
            raise OSError("echo pin timeout")
        return self.value


class SonarHealthTest(unittest.TestCase):
    def setUp(self):
        self.hw = Hardware(simulate=True)

    def tearDown(self):
        self.hw._sonar_running = False
        th = self.hw._sonar_thread
        if th is not None:
            th.join(1.0)
        self.hw.px = None

    def test_sim_is_ok(self):
        self.assertTrue(self.hw.sonar_ok)
        self.assertIsNotNone(self.hw.distance())

    def test_thread_not_running_is_ok(self):
        self.hw.px = SimpleNamespace(ultrasonic=FakeUltrasonic())
        self.assertTrue(self.hw.sonar_ok)          # scripts/tests read synchronously

    def test_failing_reads_then_recovery(self):
        us = FakeUltrasonic()
        self.hw.px = SimpleNamespace(ultrasonic=us)
        with self.assertLogs("picar_os.hardware", "WARNING") as logs:
            self.hw.start()
            self.assertTrue(wait_for(lambda: not self.hw.sonar_ok), "sonar_ok never went False")
            self.assertIsNone(self.hw.distance())   # distance() still fails to None; brain checks sonar_ok
            time.sleep(0.3)
            self.assertFalse(self.hw.sonar_ok)      # exceptions never refresh the timestamp
            for _ in range(5):
                self.hw.sonar_ok
        failing = [m for m in logs.output if "fail" in m or "not responding" in m]
        self.assertEqual(len(failing), 1, logs.output)   # warned once, not per read

        us.value, us.fail = -1, False               # "no echo" is a successful read
        self.assertTrue(wait_for(lambda: self.hw.sonar_ok), "sonar_ok did not recover on -1")
        self.assertIsNone(self.hw.distance())       # nothing in range

        us.value = 42.0
        self.assertTrue(wait_for(lambda: self.hw.distance() == 42.0))
        self.assertTrue(self.hw.sonar_ok)

    def test_none_result_counts_as_success(self):
        us = FakeUltrasonic()
        us.fail, us.value = False, None
        self.hw.px = SimpleNamespace(ultrasonic=us)
        self.hw.start()
        time.sleep(0.8)
        self.assertTrue(self.hw.sonar_ok)

    def test_dead_thread_is_not_ok(self):
        us = FakeUltrasonic()
        us.fail = False
        self.hw.px = SimpleNamespace(ultrasonic=us)
        self.hw.start()
        self.assertTrue(wait_for(lambda: self.hw.sonar_ok))
        real = self.hw._sonar_thread
        dead = threading.Thread(target=lambda: None)
        dead.start()
        dead.join()
        self.hw._sonar_thread = dead
        try:
            self.assertFalse(self.hw.sonar_ok)
        finally:
            self.hw._sonar_thread = real


# --------------------------------------------------------------------------
class SceneStaticThreadSafetyTest(unittest.TestCase):
    def test_concurrent_writer_never_raises(self):
        p = Perception(Camera(simulate=True), SimpleNamespace(s=Settings()))
        stop = threading.Event()

        def writer():
            t = 0.0
            while not stop.is_set():
                t += 0.01
                p.motion.append((t, 0.1))

        old = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)                 # force frequent thread switches
        th = threading.Thread(target=writer, daemon=True)
        th.start()
        errors = 0
        try:
            for _ in range(20000):
                try:
                    p.scene_static(2.0, now=time.monotonic())
                except RuntimeError:
                    errors += 1
        finally:
            stop.set()
            th.join(1.0)
            sys.setswitchinterval(old)
        self.assertEqual(errors, 0)


# --------------------------------------------------------------------------
class DetectorHealthTest(unittest.TestCase):
    def make(self, camera=None, **settings):
        store = SimpleNamespace(s=Settings())
        for k, v in settings.items():
            setattr(store.s, k, v)
        p = Perception(camera or Camera(simulate=True), store)
        return p

    @staticmethod
    def frame():
        return np.zeros((480, 640, 3), np.uint8)

    def test_cpu_detector_paused_when_hot(self):
        p = self.make()
        p.detector = SimpleNamespace(ok=True, detect=lambda f: [])
        p._process(self.frame(), time.monotonic())
        self.assertTrue(p.detector_healthy)
        p.thermal = "hot"
        p.objects_t = time.monotonic() - 3.0        # last result before it got hot
        p._process(self.frame(), time.monotonic())
        self.assertTrue(p.detector_ok)              # a detector exists...
        self.assertFalse(p.detector_healthy)        # ...but it is not producing results
        self.assertFalse(p.snapshot()["detector_healthy"])

    def test_stale_objects_unhealthy(self):
        p = self.make()
        p.objects_t = time.monotonic() - 2.5
        self.assertFalse(p.detector_healthy)
        p.objects_t = time.monotonic() - 1.0
        self.assertTrue(p.detector_healthy)

    def test_imx500_decode_failing(self):
        cam = SimpleNamespace(simulate=True, imx500=object(), ai_detections=[],
                              ai_t=time.monotonic() - 5.0, size=(640, 480))
        p = self.make(camera=cam)
        p._process(self.frame(), time.monotonic())
        self.assertTrue(p.detector_ok)
        self.assertFalse(p.detector_healthy)        # ai_t never advances
        cam.ai_t = time.monotonic()                 # decoding works again
        p._process(self.frame(), time.monotonic())
        self.assertTrue(p.detector_healthy)

    def test_disabled_or_paused_is_healthy(self):
        p = self.make(object_detection=False)
        p.thermal = "hot"
        self.assertTrue(p.detector_healthy)
        self.assertTrue(p.snapshot()["detector_healthy"])
        p = self.make()
        self.assertFalse(p.detector_healthy)        # enabled, never produced anything
        p.paused = True
        self.assertTrue(p.detector_healthy)


# --------------------------------------------------------------------------
class AvoidTurnAbortTest(unittest.TestCase):
    def setUp(self):
        self.cfg = Settings()

    def turn_band(self, spd):
        lo = stopping_distance(self.cfg, spd)
        return (lo + self.cfg.safe_distance) / 2, lo - 5

    def test_turn_switches_to_reverse_when_obstacle_closes(self):
        m = ObstacleAvoidMode()
        m.enter(0.0)
        spd = self.cfg.auto_speed
        far, near = self.turn_band(spd)
        cmd = m.step(sensors(10.0, far), self.cfg)
        self.assertEqual(m.state, "turn")
        self.assertGreater(cmd.speed, 0)
        turn_dir = m.turn_dir
        cmd = m.step(sensors(10.1, near), self.cfg)    # still inside the 0.35 s turn
        self.assertEqual(m.state, "reverse")
        self.assertLess(cmd.speed, 0)
        self.assertEqual(m.turn_dir, turn_dir)         # same encounter: keep the side
        self.assertEqual(cmd.steer, -30 * turn_dir)

    def test_turn_continues_while_clear_enough(self):
        m = ObstacleAvoidMode()
        m.enter(0.0)
        far, _ = self.turn_band(self.cfg.auto_speed)
        m.step(sensors(10.0, far), self.cfg)
        for d in (far, None, self.cfg.safe_distance + 50):
            cmd = m.step(sensors(10.1, d), self.cfg)
            self.assertEqual(m.state, "turn")
            self.assertGreater(cmd.speed, 0)

    def test_navigate_avoider_inherits_fix(self):
        nav = NavigateMode()
        nav.enter(0.0)
        spd = self.cfg.nav_speed
        far, near = self.turn_band(spd)
        nav.avoider.avoid(sensors(10.0, far), self.cfg, spd)
        self.assertEqual(nav.avoider.state, "turn")
        cmd = nav.avoider.avoid(sensors(10.1, near), self.cfg, spd)
        self.assertEqual(nav.avoider.state, "reverse")
        self.assertLess(cmd.speed, 0)


# --------------------------------------------------------------------------
class CalibrateMotorTestTest(unittest.TestCase):
    def test_motor_test_speed_and_text(self):
        m = CalibrateMode()
        m.enter(0.0)
        self.assertFalse(m.cliff_guard)
        m.motor_test_until = 5.0
        cmd = m.step(sensors(1.0), Settings())
        self.assertEqual(cmd.speed, 25)
        self.assertEqual(cmd.status, "motor test: lift the car - both wheels should spin FORWARD")
        self.assertEqual(m.step(sensors(6.0), Settings()).speed, 0)


# --------------------------------------------------------------------------
class FollowMirrorTest(unittest.TestCase):
    def run_follow(self, hflip=False, vflip=False):
        cfg = Settings()
        cfg.cam_hflip, cfg.cam_vflip = hflip, vflip
        m = FollowMode()
        m.enter(0.0)
        t = Target("face", x=0.5, y=0.5, size=0.1, box=(0, 0, 10, 10))
        cmd = m.step(sensors(1.0, target=t), cfg)
        return m, cmd

    def test_normal_camera(self):
        m, cmd = self.run_follow()
        self.assertGreater(m.pan, 0)                # target right of centre -> pan right
        self.assertLess(m.tilt, 10.0)

    def test_hflip_pans_the_other_way(self):
        m, cmd = self.run_follow(hflip=True)
        self.assertLess(m.pan, 0)
        self.assertLess(cmd.steer, 0)
        self.assertLess(m.tilt, 10.0)               # vertical unaffected by hflip

    def test_vflip_tilts_the_other_way(self):
        m, _ = self.run_follow(vflip=True)
        self.assertGreater(m.tilt, 10.0)
        self.assertGreater(m.pan, 0)


if __name__ == "__main__":
    unittest.main()
