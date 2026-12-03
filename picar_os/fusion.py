"""Pose estimation: an Extended Kalman Filter that fuses commanded motion,
GPS position/course and the phone compass.

State  x = [px, py, theta, v]
  px, py  metres east / north of a local anchor (the first GPS fix, or 0,0
          indoors - then the pose is pure dead reckoning and drifts)
  theta   heading in radians, compass convention: 0 = north, clockwise +
  v       forward speed, m/s

Predict (20 Hz): kinematic bicycle model driven by the commanded speed and
steering, with the speed following the command through a first-order lag.
Update: GPS position (noise = reported accuracy), compass heading, GPS course
over ground while moving. GPS outliers are rejected with a chi-square gate.

Why: GPS arrives at ~1 Hz with metres of noise and no heading when standing
still; the motion model fills the gaps and the compass/course fixes heading.
(Standard EKF localisation - see Thrun, Burgard & Fox, "Probabilistic
Robotics", ch. 3 & 7.)
"""
from __future__ import annotations

import math
import threading
import time

import numpy as np

from .gps import EARTH_R, Fix, wrap180

WHEELBASE = 0.095          # m, PiCar-X
MAX_SPEED_MPS = 0.45       # m/s at 100 % (PiCar-X top speed, same as the GPS sim)
SPEED_LAG = 0.3            # s, motor response time constant
GATE_CHI2_2DOF = 13.8      # 99.9 % - reject GPS jumps beyond this
MAX_DR_SECONDS = 10.0      # serve a fused fix this long after the last GPS update


class LocalFrame:
    """Equirectangular projection around an anchor - fine for < a few km."""

    def __init__(self, lat0: float, lon0: float) -> None:
        self.lat0, self.lon0 = lat0, lon0
        self.k = math.cos(math.radians(lat0))

    def to_xy(self, lat: float, lon: float) -> tuple[float, float]:
        x = math.radians(lon - self.lon0) * EARTH_R * self.k
        y = math.radians(lat - self.lat0) * EARTH_R
        return x, y

    def to_ll(self, x: float, y: float) -> tuple[float, float]:
        lat = self.lat0 + math.degrees(y / EARTH_R)
        lon = self.lon0 + math.degrees(x / (EARTH_R * self.k))
        return lat, lon


class PoseEKF:
    def __init__(self, store) -> None:
        self.store = store
        self.lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self.lock:
            self.x = np.zeros(4)
            self.P = np.diag([0.01, 0.01, math.radians(180) ** 2, 0.01])
            self.frame: LocalFrame | None = None
            self.heading_known = False
            self.last_gps_t: float | None = None
            self._rejects = 0
            self.updates = {"gps": 0, "compass": 0, "course": 0, "rejected": 0}

    # ------------------------------------------------------------- predict
    def predict(self, speed_pct: float, steer_deg: float, dt: float) -> None:
        if not (dt > 0 and math.isfinite(dt) and math.isfinite(speed_pct) and math.isfinite(steer_deg)):
            return                                 # one NaN would poison the state for good
        with self.lock:
            px, py, th, v = self.x
            # no speed_scale setting exists today; honour one if it is ever added
            v_cmd = speed_pct / 100.0 * getattr(self.store.s, "speed_scale", MAX_SPEED_MPS)
            a = min(1.0, dt / SPEED_LAG)
            v_new = v + (v_cmd - v) * a
            k = math.tan(math.radians(steer_deg)) / WHEELBASE
            th_new = th + v_new * k * dt
            s, c = math.sin(th), math.cos(th)
            self.x = np.array([px + v * s * dt, py + v * c * dt, (th_new + math.pi) % (2 * math.pi) - math.pi, v_new])

            F = np.eye(4)
            F[0, 2], F[0, 3] = v * c * dt, s * dt
            F[1, 2], F[1, 3] = -v * s * dt, c * dt
            F[2, 3] = k * dt * (1 - a)
            F[3, 3] = 1 - a
            # process noise grows with speed and turning (wheel slip, unknown motor response)
            q_pos = (0.02 + 0.15 * abs(v)) ** 2 * dt
            q_th = (math.radians(2) + abs(v * k) * 0.15) ** 2 * dt
            q_v = (0.05 + 0.3 * abs(v_cmd)) ** 2 * dt
            self.P = F @ self.P @ F.T + np.diag([q_pos, q_pos, q_th, q_v])

    # ------------------------------------------------------------- updates
    def _update(self, z: np.ndarray, H: np.ndarray, R: np.ndarray, innov: np.ndarray) -> None:
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innov
        self.x[2] = (self.x[2] + math.pi) % (2 * math.pi) - math.pi
        I_KH = np.eye(4) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T     # Joseph form: stays symmetric/positive

    def update_gps(self, lat: float, lon: float, accuracy: float | None, now: float | None = None) -> bool:
        """Returns False if the fix was rejected as an outlier."""
        if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
            self.updates["rejected"] += 1
            return False
        acc = float(accuracy or 5.0)
        acc = max(1.5, acc if math.isfinite(acc) else 5.0)
        now = time.monotonic() if now is None else now
        with self.lock:
            if self.frame is None or (self.last_gps_t is not None and now - self.last_gps_t > 120):
                # first fix (or long outage): anchor here, keep the heading we know
                self.frame = LocalFrame(lat, lon)
                self.x[0:2] = 0.0
                self.P[0:2, :] = 0.0
                self.P[:, 0:2] = 0.0
                self.P[0, 0] = self.P[1, 1] = acc ** 2
                self.last_gps_t = now
                self.updates["gps"] += 1
                return True
            z = np.array(self.frame.to_xy(lat, lon))
            if np.hypot(*z) > 5000:               # moved far away: re-anchor
                self.frame, self.last_gps_t = None, None
            else:
                H = np.zeros((2, 4)); H[0, 0] = H[1, 1] = 1.0
                R = np.diag([acc ** 2, acc ** 2])
                innov = z - self.x[0:2]
                S = H @ self.P @ H.T + R
                d2 = float(innov @ np.linalg.inv(S) @ innov)
                if d2 > GATE_CHI2_2DOF and self._rejects < 3:
                    self._rejects += 1
                    self.updates["rejected"] += 1
                    return False
                if d2 > GATE_CHI2_2DOF:            # persistent disagreement: trust GPS again
                    self.x[0:2] = z
                    self.P[0, 0] = self.P[1, 1] = acc ** 2
                else:
                    self._update(z, H, R, innov)
                self._rejects = 0
                self.last_gps_t = now
                self.updates["gps"] += 1
                return True
        return self.update_gps(lat, lon, accuracy, now)

    def update_heading(self, heading_deg: float, sigma_deg: float, kind: str = "compass") -> None:
        if not (math.isfinite(heading_deg) and math.isfinite(sigma_deg) and sigma_deg > 0):
            return
        z = math.radians(heading_deg)
        with self.lock:
            if not self.heading_known:
                self.x[2] = (z + math.pi) % (2 * math.pi) - math.pi
                self.P[2, :] = 0.0
                self.P[:, 2] = 0.0
                self.P[2, 2] = math.radians(sigma_deg) ** 2
                self.heading_known = True
            else:
                H = np.array([[0.0, 0.0, 1.0, 0.0]])
                innov = np.array([math.radians(wrap180(heading_deg - math.degrees(self.x[2])))])
                self._update(np.array([z]), H, np.array([[math.radians(sigma_deg) ** 2]]), innov)
            self.updates[kind] += 1

    # ------------------------------------------------------------- outputs
    @property
    def heading_deg(self) -> float:
        return math.degrees(self.x[2]) % 360

    def pose(self) -> dict:
        with self.lock:
            px, py, _, v = self.x
            sigma = math.sqrt(max(self.P[0, 0], self.P[1, 1]))
            out = {"x": round(px, 3), "y": round(py, 3), "heading": round(self.heading_deg, 1),
                   "heading_known": self.heading_known, "speed": round(v, 3), "sigma": round(sigma, 2),
                   "heading_sigma": round(math.degrees(math.sqrt(self.P[2, 2])), 1),
                   "anchored": self.frame is not None, "updates": dict(self.updates)}
            if self.frame is not None:
                lat, lon = self.frame.to_ll(px, py)
                out["lat"], out["lon"] = round(lat, 7), round(lon, 7)
            return out

    def fix(self, now: float | None = None) -> Fix | None:
        """Fused position as a Fix, while GPS updates are recent enough."""
        now = time.monotonic() if now is None else now
        with self.lock:
            if self.frame is None or self.last_gps_t is None or now - self.last_gps_t > MAX_DR_SECONDS:
                return None
            lat, lon = self.frame.to_ll(self.x[0], self.x[1])
            acc = math.sqrt(max(self.P[0, 0], self.P[1, 1]))
            return Fix(lat, lon, round(acc, 2), None, float(self.x[3]),
                       self.heading_deg if self.heading_known else None, "fused", now)

    def to_local(self, lat: float, lon: float) -> tuple[float, float] | None:
        with self.lock:
            return self.frame.to_xy(lat, lon) if self.frame else None
