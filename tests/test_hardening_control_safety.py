"""Hardening tests for the control-safety layer: brain, hardware, fail-safe, battery, EKF, map."""
import json
import math
import os
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.modules.setdefault("pwd", types.ModuleType("pwd"))  # hardware.py imports pwd (Linux only)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_picar_os import FakeHardware, FakePerception, TmpStoreMixin  # noqa: E402

from picar_os import failsafe  # noqa: E402
from picar_os.battery import CHARGE_IR_OFFSET, BatteryMonitor  # noqa: E402
from picar_os.brain import Brain  # noqa: E402
from picar_os.camera import Camera  # noqa: E402
from picar_os.failsafe import LoopWatchdog  # noqa: E402
from picar_os.fusion import PoseEKF  # noqa: E402
from picar_os.hardware import Hardware  # noqa: E402
from picar_os.mapping import OccupancyGrid  # noqa: E402
from picar_os.modes import Command, Mode  # noqa: E402
from picar_os.settings import Settings  # noqa: E402

NAN, INF = float("nan"), float("inf")


class NanMode(Mode):
    def __init__(self):
        super().__init__(name="nan", label="NaN", autonomous=True)

    def step(self, s, cfg):
        return Command(NAN, NAN, NAN, NAN, status="broken")


class FailingStopHardware(FakeHardware):
    def stop(self):
        raise OSError("I2C bus stuck")


class BrainHardeningTests(TmpStoreMixin, unittest.TestCase):
    def make(self, hw=None):
        self.hw = hw or FakeHardware()
        self.store = self.make_store()
        self.brain = Brain(self.hw, Camera(simulate=True), self.store, perception=FakePerception())
        return self.brain

    def setUp(self):
        self.make()

    def test_nan_joystick_input_does_not_become_full_throttle(self):
        for bad in (NAN, INF, -INF, "nan"):
            self.brain.manual_drive(bad, bad)
            self.assertEqual(self.brain.manual_speed, 0.0, bad)
            self.assertEqual(self.brain.manual_steer, 0.0, bad)
            self.brain.tick(time.monotonic())
            self.assertEqual(self.hw.commands[-1], (0, 0.0))

    def test_nan_look_keeps_last_camera_position(self):
        self.brain.manual_look(20, 10)
        self.brain.manual_look(NAN, INF)
        self.assertEqual((self.brain.manual_pan, self.brain.manual_tilt), (20.0, 10.0))

    def test_nan_agent_maneuver_does_not_drive(self):
        m = self.brain.agent_maneuver(NAN, NAN, NAN)
        self.assertEqual((m.speed, m.steer), (0.0, 0.0))
        self.assertLessEqual(m.until - time.monotonic(), 0.11)

    def test_nan_command_from_a_mode_stops_the_car(self):
        self.brain.modes["nan"] = NanMode()
        self.brain.set_mode("nan")
        self.brain.tick(time.monotonic())
        self.assertEqual(self.hw.commands[-1], (0, 0.0))
        self.assertTrue(math.isfinite(self.brain.telemetry["pan"]))

    def test_estop_release_does_not_replay_joystick_sent_while_stopped(self):
        self.brain.set_estop(True)
        self.brain.manual_drive(1.0, 0)               # thumb still on the joystick
        self.brain.set_estop(False)
        self.brain.tick(time.monotonic())
        self.assertEqual(self.hw.commands[-1][0], 0)

    def test_estop_engages_even_if_motor_stop_raises(self):
        self.make(FailingStopHardware())
        self.brain.set_mode("avoid")
        self.brain.set_estop(True)                    # must not raise
        self.assertTrue(self.brain.estop)
        self.assertEqual(self.brain.mode.name, "manual")
        self.brain.tick(time.monotonic())
        self.assertEqual(self.hw.commands[-1][0], 0)

    def test_failed_tick_zeroes_reported_speed(self):
        self.brain.telemetry = {"speed": 40, "status": "cruising"}
        calls = []

        def boom(now):
            self.brain._running = False
            raise OSError("grayscale read failed")
        self.brain.tick = boom
        self.hw.stop = lambda: calls.append("stop")
        self.brain._running = True
        self.brain._run()
        self.assertEqual(calls, ["stop"])
        self.assertEqual(self.brain.telemetry["speed"], 0)
        self.assertIn("hardware error", self.brain.telemetry["status"])

    def test_event_ids_unique_across_threads(self):
        def spam():
            for _ in range(500):
                self.brain.event("x")
        self.brain.events = __import__("collections").deque(maxlen=5000)
        threads = [threading.Thread(target=spam) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        ids = [e["id"] for e in self.brain.events]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(self.brain._event_id, 2000)

    def test_start_twice_runs_one_loop(self):
        self.brain.start()
        first = self.brain._thread
        self.brain.start()
        self.assertIs(self.brain._thread, first)
        self.brain.stop()


class RecordingPx:
    def __init__(self, fail_stop=False):
        self.calls, self.fail_stop = [], fail_stop

    def forward(self, s):
        self.calls.append(("forward", s))

    def backward(self, s):
        self.calls.append(("backward", s))

    def stop(self):
        self.calls.append(("stop",))
        if self.fail_stop:
            raise OSError("bus")

    def set_dir_servo_angle(self, a):
        self.calls.append(("steer", a))

    def set_cam_pan_angle(self, a):
        self.calls.append(("pan", a))

    def set_cam_tilt_angle(self, a):
        self.calls.append(("tilt", a))

    def reset(self):
        self.calls.append(("reset",))


class HardwareHardeningTests(unittest.TestCase):
    def make(self, **kw):
        hw = Hardware(simulate=True)
        hw.px = RecordingPx(**kw)
        return hw

    def test_nan_drive_is_a_stop_not_full_speed(self):
        hw = self.make()
        hw.drive(NAN, NAN)
        self.assertIn(("stop",), hw.px.calls)
        self.assertNotIn(("forward", 100), hw.px.calls)
        self.assertIn(("steer", 0.0), hw.px.calls)
        self.assertFalse(hw.moving)

    def test_nan_look_centres(self):
        hw = self.make()
        hw.look(NAN, INF)
        self.assertIn(("pan", 0.0), hw.px.calls)
        self.assertIn(("tilt", 0.0), hw.px.calls)

    def test_close_stops_motors_first_and_survives_errors(self):
        hw = self.make(fail_stop=True)
        hw.drive(30, 0)
        hw.close()                                    # must not raise
        self.assertEqual(hw.px.calls[-2:], [("stop",), ("reset",)])
        self.assertFalse(hw.moving)


class WatchdogHardeningTests(unittest.TestCase):
    def test_ready_starts_the_clock_so_a_hung_first_tick_trips(self):
        clock, fired = [100.0], []
        dog = LoopWatchdog(lambda: False, on_stall=fired.append, clock=lambda: clock[0])
        os.environ.pop("PICAR_WATCHDOG", None)
        dog.ready(arm=True)                           # the loop never beats
        clock[0] += failsafe.STALL_ANY_S
        self.assertTrue(dog.check())
        self.assertTrue(fired)

    def test_ready_unarmed_does_not_start_the_clock(self):
        dog = LoopWatchdog(lambda: True, on_stall=lambda r: None)
        dog.ready(arm=False)
        self.assertIsNone(dog._last_beat)

    def test_stop_disarms(self):
        clock, fired = [100.0], []
        dog = LoopWatchdog(lambda: True, on_stall=fired.append, clock=lambda: clock[0])
        dog.armed = True
        dog.beat()
        dog.stop()
        clock[0] += 100
        self.assertIsNone(dog.check())
        self.assertFalse(fired)

    def test_stall_resets_motors_before_logging(self):
        order = []
        orig_reset, orig_exit = failsafe.reset_motor_controller, failsafe.os._exit
        orig_critical = failsafe.log.critical
        failsafe.reset_motor_controller = lambda: order.append("reset") or True
        failsafe.os._exit = lambda code: order.append(("exit", code))
        failsafe.log.critical = lambda *a, **k: order.append("log")
        try:
            LoopWatchdog(lambda: True)._stop_and_exit("stall")
        finally:
            failsafe.reset_motor_controller, failsafe.os._exit = orig_reset, orig_exit
            failsafe.log.critical = orig_critical
        self.assertEqual(order[0], "reset")
        self.assertEqual(order[-1], ("exit", failsafe.EXIT_CODE))


class BatteryHistoryTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def monitor(self, content: bytes | None):
        path = Path(self.tmp.name) / "battery_history.json"
        if content is not None:
            path.write_bytes(content)
        return BatteryMonitor(SimpleNamespace(), SimpleNamespace(s=Settings()), history_path=path), path

    def test_corrupt_history_files_do_not_crash_start_up(self):
        for content in (b"\xff\xfe\x00garbage", b"[1, 2]", b'{"sessions": "abc"}',
                        b'{"history": [5]}', b"", b'{"charge_offset": "x"}'):
            mon, _ = self.monitor(content)
            self.assertEqual(mon.charge_offset, CHARGE_IR_OFFSET, content)
            self.assertEqual(mon.history, [], content)

    def test_loaded_charge_offset_is_clamped(self):
        mon, _ = self.monitor(json.dumps({"charge_offset": 5.0, "sessions": 3}).encode())
        self.assertEqual(mon.charge_offset, 0.2)
        self.assertEqual(mon.sessions, 3)

    def test_save_round_trip(self):
        mon, path = self.monitor(None)
        mon.history = [{"t": round(time.time()), "v": 7.5, "soc": 50.0, "c": 0}]
        mon.sessions = 2
        mon.stop()
        data = json.loads(path.read_text())
        self.assertEqual(data["sessions"], 2)
        self.assertFalse(path.with_suffix(".tmp").exists())


class FusionMappingHardeningTests(unittest.TestCase):
    def test_ekf_ignores_non_finite_inputs(self):
        ekf = PoseEKF(SimpleNamespace(s=Settings()))
        ekf.predict(NAN, 0, 0.05)
        ekf.predict(30, 0, NAN)
        self.assertFalse(ekf.update_gps(NAN, 8.0, 3.0))
        ekf.update_heading(NAN, 5.0)
        self.assertTrue(all(math.isfinite(v) for v in ekf.x))
        self.assertFalse(ekf.heading_known)
        self.assertTrue(ekf.update_gps(48.0, 8.0, NAN))
        self.assertTrue(all(math.isfinite(v) for v in ekf.P.ravel()))

    def test_grid_survives_large_pose_jumps(self):
        g = OccupancyGrid(size_m=8.0, res=0.05)
        g.update(0, 0, 0, 50)
        for x, y in ((-10.0, 0.0), (-20.0, 0.0), (0.0, 30.0), (25.0, -25.0), (-100.0, -100.0)):
            g.update(x, y, 0, 50)                     # used to raise a broadcast error
        self.assertTrue(abs(g.cx - -100.0) < 1.6 and abs(g.cy - -100.0) < 1.6)

    def test_grid_ignores_non_finite_pose(self):
        g = OccupancyGrid()
        g.update(NAN, 0, 0, 50)
        g.update(0, 0, INF, 50)
        self.assertEqual(g.updates, 0)
        g.update(0, 0, 0, NAN)                        # bad range = no echo
        self.assertEqual(g.updates, 1)


if __name__ == "__main__":
    unittest.main()


def test_vla_hold_stops_immediately():
    """A model error must not let the rest of the previous action chunk keep driving."""
    from types import SimpleNamespace
    from picar_os.modes import VLAMode
    mode = VLAMode()
    mode.enter(0.0)
    mode.load(SimpleNamespace(actions=[(30, 0, 3.0)], pan=0, tilt=-10, thought="go"), 0.0)
    assert mode.current(1.0) == (30, 0)
    mode.hold("model error: timeout")
    assert mode.current(1.0) is None and mode.remaining(1.0) == 0.0
