"""ROS 2 bridge helpers (pure Python - no rclpy needed)."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ros"))
from picar_ros_util import MjpegParser, battery_status, drive_to_twist, twist_to_drive  # noqa: E402

L, VMAX = 0.12, 0.45


class TwistTests(unittest.TestCase):
    def test_straight_and_scaling(self):
        # 0.45 m/s = 100 %, joystick full = max_speed 50 % -> clamp to 1
        self.assertEqual(twist_to_drive(0.45, 0, VMAX, 50, L), (1.0, 0.0))
        self.assertEqual(twist_to_drive(0.1125, 0, VMAX, 50, L), (0.5, 0.0))   # 25 % of 50 %
        self.assertEqual(twist_to_drive(-0.1125, 0, VMAX, 50, L)[0], -0.5)

    def test_turn_signs(self):
        # ROS: +omega = left; PiCar: negative steer = left
        _, steer = twist_to_drive(0.2, 0.5, VMAX, 50, L)
        self.assertLess(steer, 0)
        _, steer = twist_to_drive(0.2, -0.5, VMAX, 50, L)
        self.assertGreater(steer, 0)
        # reversing while turning counter-clockwise needs the wheels to the right
        _, steer = twist_to_drive(-0.2, 0.5, VMAX, 50, L)
        self.assertGreater(steer, 0)
        # tight turns saturate at the 30 deg limit; no motion just points the wheels
        self.assertEqual(twist_to_drive(0.05, 5.0, VMAX, 50, L)[1], -1.0)
        self.assertEqual(twist_to_drive(0.0, 1.0, VMAX, 50, L), (0.0, -1.0))
        self.assertEqual(twist_to_drive(math.nan, 1.0, VMAX, 50, L), (0.0, 0.0))

    def test_round_trip(self):
        speed, steer = twist_to_drive(0.2, 0.6, VMAX, 100, L)
        v, w = drive_to_twist(speed * 100, steer * 30, VMAX, L)
        self.assertAlmostEqual(v, 0.2, places=3)
        self.assertAlmostEqual(w, 0.6, delta=0.01)


class MjpegTests(unittest.TestCase):
    def part(self, data):
        return (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(data)).encode()
                + b"\r\n\r\n" + data + b"\r\n")

    def test_split_across_chunks(self):
        a, b = b"\xff\xd8AAA\xff\xd9", b"\xff\xd8B\r\n\r\nB\xff\xd9"     # body may contain CRLFCRLF
        stream = self.part(a) + self.part(b)
        p, frames = MjpegParser(), []
        for i in range(0, len(stream), 7):
            frames += p.feed(stream[i:i + 7])
        self.assertEqual(frames, [a, b])

    def test_without_length(self):
        p = MjpegParser()
        self.assertEqual(p.feed(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n\xff\xd8xy\xff\xd9\r\n"), [b"\xff\xd8xy\xff\xd9"])


class BatteryTests(unittest.TestCase):
    def test_states(self):
        self.assertEqual(battery_status({"voltage": 7.9, "soc": 70, "state": "ok"}), (7.9, 0.7, "discharging"))
        self.assertEqual(battery_status({"voltage": 8.3, "soc": 99, "charging": True})[2], "charging")
        self.assertEqual(battery_status({"state": "full", "voltage": 8.4, "soc": 100})[2], "full")
        v, pct, st = battery_status({"state": "off", "voltage": None, "soc": None})
        self.assertTrue(math.isnan(v) and math.isnan(pct))
        self.assertEqual(st, "unknown")


if __name__ == "__main__":
    unittest.main()
