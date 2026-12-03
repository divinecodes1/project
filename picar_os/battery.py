"""Battery monitor: state of charge, charging detection, runtime estimates.

Hardware facts (SunFounder Robot HAT V4 docs):
  * pack: 2 x 18650 Li-ion in series (2S), 2000 mAh, 14.8 Wh, over-discharge cut-off 6.0 V
  * voltage: MCU ADC channel A4 through a 20k/10k divider -> Vbat = Va4 * 3
  * charging: USB-C on the HAT, ~10 W, works with the power switch on or off
  * there is NO pin that reports "charging" - so it is inferred here from the voltage:
      - plugging a charger in makes the terminal voltage jump (charge current x internal resistance)
      - during constant-current charging the resting voltage climbs steadily (~5-15 mV/min)
      - when the charger reaches constant-voltage at ~8.4 V the curve flattens -> full
      - unplugging makes it drop again

State of charge comes from a typical Li-ion open-circuit-voltage curve. Driving makes the
voltage sag, which would read as a false drop in charge, so the monitor *learns* the sag
per % of motor speed (the pack's effective internal resistance) and corrects for it.
"""
from __future__ import annotations

import collections
import json
import logging
import os
import statistics
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)

PACK_WH = 14.8
CELLS = 2
FULL_V = 8.4
CUTOFF_V = 6.0
# per-cell resting voltage -> state of charge (%), typical 18650 discharge curve
OCV_CURVE = [(3.30, 0), (3.50, 3), (3.61, 5), (3.69, 10), (3.71, 15), (3.73, 20), (3.75, 25),
             (3.77, 30), (3.79, 35), (3.80, 40), (3.82, 45), (3.84, 50), (3.85, 55), (3.87, 60),
             (3.91, 65), (3.95, 70), (3.98, 75), (4.02, 80), (4.08, 85), (4.11, 90), (4.15, 95), (4.20, 100)]
CHARGE_IR_OFFSET = 0.08   # V the terminal reads high while charging (default; learned per charger -
                          # measured 0.08 V on this car with a phone charger, 2026-11-11)
STEP_V = 0.06             # V jump/drop that means a charger was (un)plugged
CHARGE_SLOPE = 3.0        # mV/min sustained rise that means charging
WARMUP_S = 90.0           # no plug-in detection right after start: boot/model-loading load sag
                          # recovers by >STEP_V and looked like a charger (false alarm 2026-11-12)
CONFIRM_S = 360.0         # a real charger must make the voltage rise over this window...
CONFIRM_SLOPE = 1.0       # ...by at least this many mV/min (below the CV region), else false alarm
# A load that switches off looks exactly like a charger: the Pi 5 alone swings ~3-10 W (about 1 A
# from the pack, ~0.1 V across its internal resistance - more than STEP_V), and the speaker amp
# sags the pack while talking. False "Charger connected" seen when the thermal governor paused
# object detection and after long spoken replies (2026-12-03). So steps only count when no known
# load (motors, speech, CPU) changed recently, and slow rises only once post-load relaxation is over.
QUIET_S = 30.0            # no load change for this long before a voltage step may mean (un)plugging
RELAX_S = 600.0           # no load change for this long before a slow rise may mean charging
CPU_STEP = 0.15           # change in CPU busy fraction (0..1, all cores) that counts as a load change
SAMPLE_S = 1.0


def soc_from_voltage(pack_v: float) -> float:
    """Pack voltage at rest -> state of charge in % (0-100)."""
    cell = pack_v / CELLS
    if cell <= OCV_CURVE[0][0]:
        return 0.0
    if cell >= OCV_CURVE[-1][0]:
        return 100.0
    for (v0, s0), (v1, s1) in zip(OCV_CURVE, OCV_CURVE[1:]):
        if v0 <= cell <= v1:
            return s0 + (s1 - s0) * (cell - v0) / (v1 - v0)
    return 0.0


def slope_per_min(points: list[tuple[float, float]]) -> float | None:
    """Least-squares slope of (t, value) points, in value-units per minute."""
    if len(points) < 5:
        return None
    t0 = points[0][0]
    xs = [(t - t0) / 60 for t, _ in points]
    ys = [v for _, v in points]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den < 1e-9:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


class BatteryMonitor:
    def __init__(self, hw, store, speed_fn=lambda: 0.0, history_path: Path | None = None,
                 on_event=None) -> None:
        self.hw, self.store = hw, store
        self.speed_fn = speed_fn
        self.on_event = on_event or (lambda text, level="info", say=False: None)
        self.history_path = history_path
        self.lock = threading.Lock()

        self.raw: collections.deque[tuple[float, float]] = collections.deque(maxlen=30)   # (t, v)
        self.rest: collections.deque[tuple[float, float]] = collections.deque(maxlen=900)  # idle V, 15 min
        self.socs: collections.deque[tuple[float, float]] = collections.deque(maxlen=1200)  # (t, soc), 20 min
        self.voltage: float | None = None        # filtered, load-compensated pack voltage
        self.measured: float | None = None       # last raw reading
        self.soc: float | None = None
        self.state = "unknown"                   # unknown | off | discharging | charging | full
        self.charging = False
        self.sag_per_pct = 0.004                 # V per % motor speed, learned
        self.charge_offset = CHARGE_IR_OFFSET    # V, learned from the plug-in step
        self.confirmed = False                   # charging proven by a real voltage rise (or near full)
        self.busy_fn = lambda: False             # True while a known non-motor load runs (speech)
        self._load_t = -1e9                      # last time a known load started, stopped or changed
        self.cpu: collections.deque[tuple[float, float]] = collections.deque(maxlen=40)   # (t, busy 0..1)
        self._cpu_prev: tuple[int, int] | None = None
        self._v_idle: float | None = None
        self._move_t = -1e9
        self._move_start: float | None = None
        self._zero = 0
        self._t_first: float | None = None       # time of the first valid reading (warm-up)
        self._warm = False
        self._full_since: float | None = None
        self._announced: set[str] = set()
        self.session: dict | None = None         # current charging session
        self.sessions = 0
        self.history: list[dict] = []            # 1 point per minute, last 24 h
        self._hist_t = 0.0
        self._saved_t = time.time()
        self._running = False
        self._load_history()

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        self._running = True
        threading.Thread(target=self._run, name="battery", daemon=True).start()

    def stop(self) -> None:
        self._running = False
        # the sampling thread mutates history under the lock; don't hang shutdown if it is stuck
        if self.lock.acquire(timeout=2.0):
            try:
                self._save_history()
            finally:
                self.lock.release()

    def _run(self) -> None:
        while self._running:
            try:
                busy = False
                try:
                    busy = bool(self.busy_fn())
                except Exception:  # noqa: BLE001
                    pass
                self.sample(time.monotonic(), self.hw.battery(), abs(float(self.speed_fn() or 0)),
                            cpu=self._read_cpu(), busy=busy)
            except Exception:  # noqa: BLE001
                log.exception("battery sample failed")
            time.sleep(SAMPLE_S)

    def _read_cpu(self) -> float | None:
        """CPU busy fraction (0..1, all cores) since the last call, from /proc/stat. None off Linux."""
        try:
            with open("/proc/stat", encoding="ascii") as f:
                vals = [int(x) for x in f.readline().split()[1:]]
        except (OSError, ValueError):
            return None
        idle, total = vals[3] + (vals[4] if len(vals) > 4 else 0), sum(vals)
        prev, self._cpu_prev = self._cpu_prev, (idle, total)
        if prev is None or total <= prev[1]:
            return None
        return 1.0 - (idle - prev[0]) / (total - prev[1])

    def _track_load(self, now: float, cpu: float | None, busy: bool) -> None:
        """Remember when a known load last changed: speech, or a sustained CPU step."""
        if busy:
            self._load_t = now
        if cpu is None:
            return
        self.cpu.append((now, cpu))
        recent = [c for t, c in self.cpu if now - t <= 5]
        before = [c for t, c in self.cpu if 10 <= now - t <= 25]
        if len(recent) >= 3 and len(before) >= 5 and \
                abs(statistics.median(recent) - statistics.median(before)) >= CPU_STEP:
            self._load_t = now

    def quiet_for(self, now: float) -> float:
        """Seconds since the motors moved or a known load changed."""
        return now - max(self._move_t, self._load_t)

    # ------------------------------------------------------------- core
    def sample(self, now: float, v: float | None, speed: float, cpu: float | None = None,
               busy: bool = False) -> None:
        """Process one voltage reading. Public so tests can drive it.
        cpu: CPU busy fraction 0..1 (None = unknown); busy: a non-motor load such as speech is on."""
        with self.lock:
            if v is None:
                return
            if v < 1.0:                              # HAT switched off: ADC reads 0
                self._zero += 1
                if self._zero >= 3 and self.state != "off":
                    self.state, self.voltage, self.soc, self.charging = "off", None, None, False
                    self.raw.clear(); self.rest.clear()
                    self._t_first, self._warm = None, False   # power-on transient: warm up again
                    self._cached = self._compute_status()
                    self.on_event("Battery reads 0 V - the power switch seems to be off. "
                                  "Motors and servos won't move until it's on.", "warn")
                return
            if not 3.0 < v < 10.0:                   # glitch
                return
            if self.state == "off":
                self.state = "unknown"
                self.on_event("Battery power is on.")
            self._zero = 0
            self.measured = v
            self._track_load(now, cpu, busy)
            if self._t_first is None:
                self._t_first = now
            if not self._warm and now - self._t_first >= WARMUP_S:
                self._warm = True
                self.rest.clear()                    # start-up load transients must not feed the trend

            moving = speed > 1.0
            if moving:
                self._move_t = now
                self._move_start = self._move_start or now
            else:
                self._move_start = None
            settled = now - self._move_t > 2.0       # voltage needs ~2 s to recover after driving

            # learn the voltage sag per % speed (effective internal resistance)
            if settled:
                self._v_idle = v if self._v_idle is None else 0.8 * self._v_idle + 0.2 * v
            elif moving and speed >= 15 and self._v_idle and now - (self._move_start or now) > 1.5:
                k = (self._v_idle - v) / speed
                if 0.0 <= k <= 0.02:
                    self.sag_per_pct = 0.95 * self.sag_per_pct + 0.05 * k
            v_comp = v + self.sag_per_pct * speed if moving else v

            self.raw.append((now, v_comp))
            med = statistics.median(x for _, x in list(self.raw)[-5:])
            self.voltage = med if self.voltage is None else 0.85 * self.voltage + 0.15 * med
            if settled:
                self.rest.append((now, v))

            self._detect_charging(now, settled)

            soc_v = self.voltage - (self.charge_offset if self.charging and self.state != "full" else 0.0)
            soc = soc_from_voltage(soc_v)
            if self.state == "full":
                soc = 100.0
            if self.soc is None:
                self.soc = soc
            else:
                # charge only moves one way at a time; small smoothing hides ADC noise
                self.soc = 0.9 * self.soc + 0.1 * soc
            self.socs.append((now, self.soc))
            if self.state in ("unknown",) and len(self.raw) >= 5:
                self.state = "charging" if self.charging else "discharging"
            self._milestones()
            self._record_history()
            self._cached = self._compute_status()

    def _detect_charging(self, now: float, settled: bool) -> None:
        rest = list(self.rest)
        # --- step: compare the last ~5 s with 10-25 s ago (idle samples only)
        recent = [v for t, v in rest if now - t <= 5]
        before = [v for t, v in rest if 10 <= now - t <= 25]
        delta = (statistics.median(recent) - statistics.median(before)) if len(recent) >= 3 and len(before) >= 5 else 0.0
        # --- trend over the last 3 minutes
        window = [(t, v) for t, v in rest if now - t <= 180]
        span = window[-1][0] - window[0][0] if len(window) > 1 else 0
        slope = slope_per_min(window)
        slope_mv = slope * 1000 if slope is not None and span >= 120 else None
        self.slope_mv = slope_mv

        quiet = self.quiet_for(now)
        step_up = delta >= STEP_V and quiet > QUIET_S
        step_down = delta <= -STEP_V and quiet > QUIET_S
        if not self.charging:
            rising = slope_mv is not None and slope_mv >= CHARGE_SLOPE and quiet >= RELAX_S
            if settled and self._warm and (step_up or rising):
                v_before = statistics.median(before) if step_up else None
                if step_up:
                    # the jump *is* the charger's IR offset: learn it (smoothed across sessions)
                    self.charge_offset = round(0.5 * self.charge_offset + 0.5 * min(0.2, max(0.03, delta)), 3)
                self._set_charging(True, now, v_before)
        else:
            falling = slope_mv is not None and slope_mv <= -2.0 and self.state != "full" and quiet >= 180
            if step_down or falling:
                v_before = statistics.median(before) if step_down else None
                if step_down and self.state != "full":
                    # the unplug drop is a second measurement of the same IR offset
                    self.charge_offset = round(0.5 * self.charge_offset + 0.5 * min(0.2, max(0.03, -delta)), 3)
                self._set_charging(False, now, v_before)
            elif self.voltage and self.voltage >= FULL_V - 0.12 and slope_mv is not None and abs(slope_mv) < 1.0:
                self._full_since = self._full_since or now
                if now - self._full_since > 120 and self.state != "full":
                    self.state = "full"
                    self.confirmed = True
                    self.on_event("Fully charged! You can unplug me now - leaving it plugged in for hours "
                                  "isn't good for the battery.", say=True)
            else:
                self._full_since = None
                self._check_plausible(now, rest)

    def _check_plausible(self, now: float, rest: list[tuple[float, float]]) -> None:
        """Below the constant-voltage region a real charger always makes the voltage climb.
        If it hasn't for CONFIRM_S, the 'plug-in' was a load change - revert, or the state
        would stay stuck at charging (an idle pack discharges too slowly to trip the unplug test)."""
        if self.confirmed or not self.session or now - self.session.get("_t0", now) < CONFIRM_S:
            return
        if (self.voltage or 0) >= FULL_V - 0.15:
            self.confirmed = True                   # constant-voltage region: only a charger gets here
            return
        window = [(t, v) for t, v in rest if now - t <= CONFIRM_S]
        if len(window) < 2 or window[-1][0] - window[0][0] < 0.8 * CONFIRM_S:
            return
        slope = slope_per_min(window)
        if slope is None:
            return
        if slope * 1000 >= CONFIRM_SLOPE:
            self.confirmed = True                   # the voltage really climbs: a charger
            return
        self.charging = False
        self.confirmed = False
        self.state = "discharging"
        self.sessions = max(0, self.sessions - 1)
        self.session = None
        self._full_since = None
        self.soc = soc_from_voltage(self.voltage or 0)
        self.rest.clear()
        self.socs.clear()
        self.on_event("False alarm: the voltage isn't rising, so no charger is connected. "
                      "Back on battery power.", "warn")

    def _set_charging(self, on: bool, now: float, v_before: float | None = None) -> None:
        if on:
            # charge level at plug-in, from the resting voltage *before* the IR jump
            rest_v = v_before if v_before is not None else (self.voltage or 0) - self.charge_offset
            start_soc = soc_from_voltage(rest_v) if rest_v > 0 else (self.soc or 0)
            self.charging = True
            self.confirmed = (self.voltage or 0) >= FULL_V - 0.15
            self.state = "charging"
            self.sessions += 1
            self.session = {"start": time.time(), "start_soc": round(start_soc, 1), "_t0": now}
            if start_soc < 78:
                self._announced.discard("80")          # announce 80 % only when actually crossing it
            else:
                self._announced.add("80")
            self.soc = start_soc                         # don't let the IR jump inflate the reading
            self.on_event("Charger connected. Charging.", say=True)
        else:
            was_full = self.state == "full"
            # level at unplug = last charging voltage minus the charger's IR offset
            charging_v = v_before if v_before is not None else (self.voltage or 0)
            end_soc = 100.0 if was_full else soc_from_voltage(charging_v - self.charge_offset)
            self.charging = False
            self.confirmed = False
            self.state = "discharging"
            self._full_since = None
            if self.session:
                gained = end_soc - self.session["start_soc"]
                minutes = (now - self.session.get("_t0", now)) / 60
                self.on_event(f"Charger disconnected{' - battery full' if was_full else ''}. "
                              f"Gained about {max(0, gained):.0f} percent in {minutes:.0f} minutes.", say=True)
            self.session = None
        # trend history is meaningless across the transition
        self.rest.clear()
        self.socs.clear()

    def _milestones(self) -> None:
        if self.soc is None:
            return
        cfg = self.store.s
        if self.on_charger:
            if self.soc >= 80 and "80" not in self._announced:
                self._announced.add("80")
                self.on_event("Battery at 80 percent.", say=True)
            self._announced.discard("low"); self._announced.discard("critical")
            return
        if self.soc <= cfg.critical_battery_pct and "critical" not in self._announced:
            self._announced.add("critical")
            self.on_event(f"Battery critical, {self.soc:.0f} percent. Autopilot is disabled. Please charge me now.",
                          "warn", say=True)
        elif self.soc <= cfg.low_battery_pct and "low" not in self._announced:
            self._announced.add("low")
            self.on_event(f"Battery low, {self.soc:.0f} percent. Please charge me soon.", "warn", say=True)
        if self.soc > cfg.low_battery_pct + 5:
            self._announced.discard("low")
        if self.soc > cfg.critical_battery_pct + 5:
            self._announced.discard("critical")

    # ------------------------------------------------------------- estimates
    def rate_pct_per_h(self) -> float | None:
        pts = [(t, s) for t, s in self.socs if self.socs[-1][0] - t <= 600]
        if not pts or pts[-1][0] - pts[0][0] < 180:
            return None
        s = slope_per_min(pts)
        return None if s is None else s * 60

    def estimates(self) -> dict:
        """Minutes to empty (discharging) or to full (charging), measured or modelled."""
        if self.soc is None:
            return {}
        rate = self.rate_pct_per_h()
        if self.charging and self.state != "full":
            if rate is not None and rate > 2:
                minutes = (100 - self.soc) / rate * 60
                basis = "measured"
            else:
                minutes = (100 - self.soc) / 100 * PACK_WH / 8.5 * 60   # ~10 W charger, ~85 % efficient
                basis = "estimated"
            if self.soc < 80:                                         # constant-voltage taper above ~80 %
                minutes += 20
            return {"to_full_min": round(minutes), "rate_pct_h": None if rate is None else round(rate, 1),
                    "basis": basis}
        if self.state == "full":
            return {"to_full_min": 0}
        usable = max(0.0, self.soc - 3)                                  # keep a reserve above cut-off
        if rate is not None and rate < -1:
            minutes, basis = usable / -rate * 60, "measured"
        else:
            watts = 4.5 + 0.06 * abs(float(self.speed_fn() or 0))     # Pi 5 + HAT idle, plus motors
            minutes, basis = usable / 100 * PACK_WH * 0.9 / watts * 60, "estimated"
        # on battery the charge can't rise: a rising estimate is the voltage recovering after a
        # load (CPU burst, motors), so don't show it as a "+%/h" rate
        shown = None if rate is None or rate >= 0 else round(rate, 1)
        return {"to_empty_min": round(minutes), "rate_pct_h": shown, "basis": basis}

    @property
    def on_charger(self) -> bool:
        """Charging, and proven by the voltage: only then may battery protection relax."""
        return self.charging and self.confirmed

    @property
    def critical(self) -> bool:
        return (not self.on_charger and self.soc is not None
                and self.soc <= self.store.s.critical_battery_pct)

    @property
    def low(self) -> bool:
        return not self.on_charger and self.soc is not None and self.soc <= self.store.s.low_battery_pct

    def status(self) -> dict:
        """Cached once per sample (1 Hz) so the 20 Hz control loop stays cheap."""
        cached = getattr(self, "_cached", None)
        if cached is not None:
            return cached
        with self.lock:
            return self._compute_status()

    def _compute_status(self) -> dict:
        out = {
            "state": self.state,
            "charging": self.charging,
            "charge_confirmed": self.on_charger,
            "voltage": round(self.voltage, 2) if self.voltage else None,
            "measured": round(self.measured, 2) if self.measured else None,
            "soc": round(self.soc) if self.soc is not None else None,
            "low": self.low, "critical": self.critical,
            "sag_mv_per_pct": round(self.sag_per_pct * 1000, 1),
            "charge_offset_v": self.charge_offset,
            "internal_resistance_mohm": self._ir_estimate(),
            "sessions": self.sessions,
            "session": {k: v for k, v in self.session.items() if not k.startswith("_")} if self.session else None,
            "pack": {"cells": CELLS, "wh": PACK_WH, "mah": 2000, "full_v": FULL_V, "cutoff_v": CUTOFF_V},
        }
        out.update(self.estimates())
        return out

    def _ir_estimate(self) -> int | None:
        # motors draw roughly 1.5 A at 100 % on a PiCar-X -> R = sag / I
        r = self.sag_per_pct * 100 / 1.5
        return round(r * 1000) if 0 < r < 2 else None

    # ------------------------------------------------------------- history
    def _record_history(self) -> None:
        wall = time.time()
        if wall - self._hist_t < 60 or self.voltage is None:
            return
        self._hist_t = wall
        self.history.append({"t": round(wall), "v": round(self.voltage, 3),
                             "soc": round(self.soc or 0, 1), "c": int(self.charging)})
        cutoff = wall - 24 * 3600
        while self.history and self.history[0]["t"] < cutoff:
            self.history.pop(0)
        if wall - self._saved_t > 300:
            self._save_history()

    def _load_history(self) -> None:
        if not self.history_path:
            return
        # A power cut can leave this file truncated or full of garbage: never let that stop start-up.
        try:
            data = json.loads(self.history_path.read_text(encoding="utf-8"))
            history = [h for h in data.get("history", []) if h["t"] > time.time() - 24 * 3600]
            sessions = max(0, int(data.get("sessions", 0)))
            offset = float(data.get("charge_offset", CHARGE_IR_OFFSET))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            if not isinstance(exc, FileNotFoundError):
                log.warning("ignoring unreadable battery history %s: %s", self.history_path, exc)
            return
        self.history, self.sessions = history, sessions
        # same bounds as the learning in _detect_charging; a bad value would skew every SoC
        self.charge_offset = min(0.2, max(0.03, offset)) if offset == offset else CHARGE_IR_OFFSET

    def _save_history(self) -> None:
        if not self.history_path:
            return
        self._saved_t = time.time()
        try:
            self.history_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.history_path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"history": self.history, "sessions": self.sessions,
                           "charge_offset": self.charge_offset}, f)
                f.flush()
                os.fsync(f.fileno())               # data on disk before the rename: power-cut safe
            tmp.replace(self.history_path)
        except OSError as exc:
            log.warning("could not save battery history: %s", exc)
