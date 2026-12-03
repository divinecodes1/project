"""Thread-safe hardware layer around SunFounder's ``Picarx``.

Every call that touches the Robot HAT goes through ``self.lock`` so the
control loop and web-request handlers never talk to I2C at the same time.
If the PiCar-X libraries or the HAT are not available, the class falls back
to a simulation so the web UI can still be developed and tested.
"""
from __future__ import annotations

import logging
import math
import os
import pwd
import random
import threading
import time

log = logging.getLogger(__name__)

# Picarx stores calibration via fileDB(..., os.getlogin()). os.getlogin()
# raises OSError when there is no controlling terminal (e.g. under systemd),
# so fall back to the effective user name.
try:
    os.getlogin()
except OSError:
    os.getlogin = lambda: pwd.getpwuid(os.getuid()).pw_name  # type: ignore[assignment]


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


class Hardware:
    STEER_LIMIT = 30          # Picarx.DIR_MIN/MAX
    PAN_LIMIT = (-90, 90)
    TILT_LIMIT = (-35, 65)
    SONAR_STALE = 0.5         # s without a successful ultrasonic read -> sensor fault

    def __init__(self, simulate: bool = False) -> None:
        self.lock = threading.RLock()
        self.simulated = simulate
        self.px = None
        if not simulate:
            try:
                from picarx import Picarx
                self.px = Picarx()
            except Exception as exc:  # noqa: BLE001 - any failure -> simulate
                log.warning("PiCar-X hardware unavailable (%s); using simulation", exc)
                self.simulated = True

        # last values sent, so unchanged commands do not spam the I2C bus
        self._speed: float | None = None
        self._cmd_speed = 0.0      # set *before* the I2C write: a write that hangs still counts as moving
        self._steer: float | None = None
        self._pan: float | None = None
        self._tilt: float | None = None
        self._last_refresh = 0.0
        self._batt_adc = None
        self._sim_dist = 120.0
        self.sim_batt = 7.75          # simulated pack voltage
        self.sim_charger = False      # simulated USB-C charger plugged in
        self._sim_refs = {"line": [1000.0] * 3, "cliff": [500.0] * 3}   # picarx defaults
        self._sim_batt_t = time.monotonic()
        # the ultrasonic sensor is read in its own thread: a missing echo costs
        # ~40 ms, which must never stall the 20 Hz control loop
        self._sonar: tuple[float | None, float] = (None, 0.0)
        self._sonar_running = False
        # time of the last read that returned without raising ("no echo" counts:
        # it means nothing in range); exceptions never refresh it
        self._sonar_ok_t = 0.0
        self._sonar_thread: threading.Thread | None = None
        self._sonar_failing = False

    def start(self) -> None:
        if self.px and not self._sonar_running:
            self._sonar_running = True
            self._sonar_ok_t = time.monotonic()      # grace period until the first ping
            self._sonar_failing = False
            self._sonar_thread = threading.Thread(target=self._sonar_loop, name="sonar", daemon=True)
            self._sonar_thread.start()

    def _sonar_loop(self) -> None:
        # Ultrasonic uses plain GPIO (not the HAT's I2C MCU), so no bus lock is needed.
        while self._sonar_running:
            try:
                value = self.px.ultrasonic.read(times=1)
                now = time.monotonic()
                self._sonar = (round(value, 1) if value is not None and value > 0 else None, now)
                self._sonar_ok_t = now
                if self._sonar_failing:
                    self._sonar_failing = False
                    log.warning("ultrasonic sensor recovered")
            except Exception as exc:  # noqa: BLE001
                log.debug("sonar read failed: %s", exc)
                if not self._sonar_failing and time.monotonic() - self._sonar_ok_t > self.SONAR_STALE:
                    self._sonar_failing = True
                    log.warning("ultrasonic sensor failing (%s) - distance unavailable", exc)
            time.sleep(0.03)   # ~20 readings/s, and lets echoes die down between pings

    @property
    def sonar_ok(self) -> bool:
        """False when the sonar thread runs but has had no successful read for
        SONAR_STALE seconds (reads raising, or the thread died). A "no echo"
        reading is a success: it means nothing in range. True in simulation and
        when the thread is not running (distance() then reads synchronously)."""
        if not self.px or not self._sonar_running:
            return True
        th = self._sonar_thread
        ok = (th is None or th.is_alive()) and time.monotonic() - self._sonar_ok_t <= self.SONAR_STALE
        if not ok and not self._sonar_failing:     # e.g. a hung read or a dead thread
            self._sonar_failing = True
            log.warning("ultrasonic sensor not responding - distance unavailable")
        return ok

    # ------------------------------------------------------------------ motion
    def drive(self, speed: float, steer: float) -> None:
        """speed -100..100 (positive = forward), steer -30..30 degrees."""
        # clamp() turns NaN into the upper limit (full speed / full lock): treat it as stop
        if not math.isfinite(speed):
            log.error("non-finite drive speed %r - stopping", speed)
            speed = 0.0
        if not math.isfinite(steer):
            steer = 0.0
        speed = round(clamp(speed, -100, 100))
        steer = round(clamp(steer, -self.STEER_LIMIT, self.STEER_LIMIT), 1)
        now = time.monotonic()
        refresh = now - self._last_refresh > 1.0
        with self.lock:
            steer_changed = steer != self._steer
            if steer_changed or refresh:
                if self.px:
                    self.px.set_dir_servo_angle(steer)
                self._steer = steer
            # forward()/backward() scale the inner wheel by the steering angle,
            # so a steering change must re-send the speed too.
            if speed != self._speed or steer_changed or refresh:
                self._cmd_speed = speed
                if self.px:
                    if speed > 0:
                        self.px.forward(speed)
                    elif speed < 0:
                        self.px.backward(-speed)
                    else:
                        self.px.stop()
                self._speed = speed
            if refresh:
                self._last_refresh = now

    def stop(self) -> None:
        with self.lock:
            if self.px:
                self.px.stop()
            self._speed = 0
            self._cmd_speed = 0.0

    @property
    def moving(self) -> bool:
        """True if the motors may be turning (lock-free: read by the fail-safe watchdog)."""
        return bool(self._cmd_speed) or bool(self._speed)

    def look(self, pan: float, tilt: float) -> None:
        pan = pan if math.isfinite(pan) else 0.0
        tilt = tilt if math.isfinite(tilt) else 0.0
        pan = round(clamp(pan, *self.PAN_LIMIT), 1)
        tilt = round(clamp(tilt, *self.TILT_LIMIT), 1)
        with self.lock:
            if pan != self._pan:
                if self.px:
                    self.px.set_cam_pan_angle(pan)
                self._pan = pan
            if tilt != self._tilt:
                if self.px:
                    self.px.set_cam_tilt_angle(tilt)
                self._tilt = tilt

    def invalidate(self) -> None:
        """Forget cached outputs so the next command is always re-sent."""
        self._speed = self._steer = self._pan = self._tilt = None

    # ----------------------------------------------------------------- sensors
    def distance(self) -> float | None:
        """Ultrasonic distance in cm, or None when there is no echo."""
        if not self.px:
            self._sim_dist = clamp(self._sim_dist + random.uniform(-5, 5), 5, 300)
            return round(self._sim_dist, 1)
        if not self._sonar_running:            # thread not started (e.g. scripts/tests)
            value = self.px.ultrasonic.read(times=1)
            return round(value, 1) if value is not None and value > 0 else None
        value, t = self._sonar
        return value if time.monotonic() - t < 0.5 else None

    def grayscale(self) -> list[int]:
        with self.lock:
            if not self.px:
                return [random.randint(1400, 1600) for _ in range(3)]
            return [int(v) for v in self.px.get_grayscale_data()]

    def line_status(self, values: list[int]) -> list[int]:
        """1 = sensor sees the (dark) line, 0 = floor."""
        ref = self.line_reference
        return [1 if v <= ref[i] else 0 for i, v in enumerate(values)]

    def is_cliff(self, values: list[int]) -> bool:
        ref = self.cliff_reference
        return any(v <= ref[i] for i, v in enumerate(values))

    def battery(self) -> float | None:
        with self.lock:
            if not self.px:
                return self._sim_battery()
            try:
                if self._batt_adc is None:
                    from robot_hat import ADC
                    self._batt_adc = ADC("A4")
                return round(self._batt_adc.read_voltage() * 3, 2)
            except Exception as exc:  # noqa: BLE001
                log.debug("battery read failed: %s", exc)
                return None

    def _sim_battery(self) -> float:
        """Simulated 2S pack: drains with load, charges (with IR jump and CV taper) on a charger."""
        now = time.monotonic()
        dt, self._sim_batt_t = now - self._sim_batt_t, now
        speed = abs(self._speed or 0)
        if self.sim_charger:
            rate = 0.004 if self.sim_batt < 8.2 else 0.0008     # V/s: fast-forwarded CC, then CV taper
            self.sim_batt = min(8.35, self.sim_batt + rate * dt)
            return round(self.sim_batt + (0.12 if self.sim_batt < 8.3 else 0.03) + random.uniform(-0.01, 0.01), 3)
        self.sim_batt = max(6.2, self.sim_batt - (0.0004 + 0.00002 * speed) * dt)
        return round(self.sim_batt - 0.004 * speed + random.uniform(-0.01, 0.01), 3)

    # ------------------------------------------------------------- calibration
    @property
    def line_reference(self) -> list[float]:
        return list(self.px.line_reference) if self.px else list(self._sim_refs["line"])

    @property
    def cliff_reference(self) -> list[float]:
        return list(self.px.cliff_reference) if self.px else list(self._sim_refs["cliff"])

    def calibration(self) -> dict:
        if not self.px:
            return {"steer": 0.0, "pan": 0.0, "tilt": 0.0, "motors": [1, 1],
                    "line_reference": self.line_reference,
                    "cliff_reference": self.cliff_reference}
        px = self.px
        return {
            "steer": float(px.dir_cali_val),
            "pan": float(px.cam_pan_cali_val),
            "tilt": float(px.cam_tilt_cali_val),
            "motors": list(px.cali_dir_value),
            "line_reference": self.line_reference,
            "cliff_reference": self.cliff_reference,
        }

    def set_servo_offset(self, servo: str, offset: float, save: bool) -> None:
        """Apply (and optionally save) a servo trim, then move it to 0 degrees."""
        offset = round(clamp(offset, -20, 20), 2)
        with self.lock:
            if self.px:
                px = self.px
                if servo == "steer":
                    px.dir_servo_calibrate(offset) if save else setattr(px, "dir_cali_val", offset)
                elif servo == "pan":
                    px.cam_pan_servo_calibrate(offset) if save else setattr(px, "cam_pan_cali_val", offset)
                elif servo == "tilt":
                    px.cam_tilt_servo_calibrate(offset) if save else setattr(px, "cam_tilt_cali_val", offset)
                else:
                    raise ValueError(f"unknown servo {servo!r}")
            self.invalidate()
            self.drive(0, 0)
            self.look(0, 0)

    def set_motor_direction(self, motor: int, value: int) -> None:
        """motor 1 = left, 2 = right; value 1 or -1. Saved immediately."""
        if motor not in (1, 2) or value not in (1, -1):
            raise ValueError("motor must be 1|2 and value 1|-1")
        with self.lock:
            if self.px:
                self.px.motor_direction_calibrate(motor, value)
            self.invalidate()

    def set_line_reference(self, ref: list[float]) -> None:
        with self.lock:
            if self.px:
                self.px.set_line_reference([round(v) for v in ref])
            else:
                self._sim_refs["line"] = [float(round(v)) for v in ref]

    def set_cliff_reference(self, ref: list[float]) -> None:
        with self.lock:
            if self.px:
                self.px.set_cliff_reference([round(v) for v in ref])
            else:
                self._sim_refs["cliff"] = [float(round(v)) for v in ref]

    # ------------------------------------------------------------------- misc
    def enable_speaker(self) -> None:
        if self.px:
            try:
                from robot_hat.utils import enable_speaker
                enable_speaker()
            except Exception as exc:  # noqa: BLE001
                log.warning("could not enable speaker: %s", exc)

    def close(self) -> None:
        self._sonar_running = False
        with self.lock:
            if self.px:
                # stop the wheels first: reset() also moves the servos and may fail half-way
                try:
                    self.px.stop()
                except Exception as exc:  # noqa: BLE001
                    log.error("motor stop on close failed: %s", exc)
                try:
                    self.px.reset()
                except Exception as exc:  # noqa: BLE001
                    log.error("hardware reset on close failed: %s", exc)
            self._speed = 0
            self._cmd_speed = 0.0
