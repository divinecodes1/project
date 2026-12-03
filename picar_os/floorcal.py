"""Floor (grayscale) sensor calibration: collects samples and works out the line and edge thresholds.

The PiCar-X has three downward IR sensors (left, middle, right) on a 12-bit ADC: bright or
close surfaces read high, dark surfaces read lower, and thin air reads close to 0.

  floor - the normal floor the car drives on            -> line threshold (with "line")
  line  - black tape under the sensors                  -> line threshold (with "floor")
  dark  - the darkest surface the car should drive on   -> edge threshold (with "air")
  air   - the car held up in the air                    -> edge threshold

Taking the same sample again adds to it: ground samples keep the darkest reading per sensor
(so floors with dark boards or a rug are covered, and thin tape can be put under each sensor
in turn) and the air sample keeps the brightest. Saving is all-or-nothing.
"""
from __future__ import annotations

import statistics
import time

KINDS = ("floor", "line", "dark", "air")
NAMES = ("left", "middle", "right")
ADC_MAX = 4095

LINE_MIN_GAP = 100      # floor must read at least this much brighter than the tape
EDGE_MIN_GAP = 60       # darkest ground must read at least this much above air
STILL_ABS = 60          # a sample is "still" if every sensor moved less than this...
STILL_REL = 0.15        # ...or less than 15 % of its reading
GROUND_LOW = 30         # a ground sample this low looks like the car is in the air
AIR_HIGH = 400          # an air sample this high looks like it is near a surface


class CalibrationError(Exception):
    """A sample or save that can't be used; the message says what to do."""


def _fmt(values) -> str:
    return " / ".join(str(round(v)) for v in values)


def summarise(reads: list[list[int]]) -> tuple[list[int], list[int]]:
    """Median and spread (max - min) per sensor."""
    if not reads or any(len(r) != 3 for r in reads):
        raise CalibrationError("The floor sensors returned no usable readings - check the sensor cable.")
    med = [round(statistics.median(r[i] for r in reads)) for i in range(3)]
    spread = [max(r[i] for r in reads) - min(r[i] for r in reads) for i in range(3)]
    return med, spread


class FloorCalibration:
    def __init__(self) -> None:
        self.samples: dict[str, dict] = {}
        self.previous: dict | None = None      # thresholds before the last save, for undo

    # ---------------------------------------------------------------- samples
    def add(self, kind: str, reads: list[list[int]], now: float | None = None) -> list[str]:
        """Add a sample from raw reads; returns warnings (empty if it looks fine)."""
        if kind not in KINDS:
            raise CalibrationError(f"Unknown sample {kind!r}")
        med, spread = summarise(reads)
        moving = [NAMES[i] for i in range(3) if spread[i] > max(STILL_ABS, STILL_REL * med[i])]
        if moving:
            raise CalibrationError(f"The {', '.join(moving)} sensor reading changed while sampling "
                                   f"({_fmt(spread)} counts). Hold the car still and take the sample again.")

        warnings = []
        if any(v >= ADC_MAX - 5 for v in med):
            warnings.append(f"A sensor reads the maximum ({_fmt(med)}): the surface is too shiny "
                            "or too close to the sensor.")
        if kind == "air":
            high = [NAMES[i] for i in range(3) if med[i] > AIR_HIGH]
            if high:
                warnings.append(f"The {', '.join(high)} sensor still sees something ({_fmt(med)}). "
                                "Hold the car at least 10 cm up, away from the table, your hand and cables.")
        else:
            low = [NAMES[i] for i in range(3) if med[i] < GROUND_LOW]
            if low:
                warnings.append(f"The {', '.join(low)} sensor reads almost nothing on the ground ({_fmt(med)}). "
                                "Is the car flat on the surface? If it is, check that sensor's cable.")

        old = self.samples.get(kind)
        if old:
            pick = max if kind == "air" else min
            med = [pick(a, b) for a, b in zip(old["values"], med)]
        self.samples[kind] = {"values": med, "n": (old["n"] + 1) if old else 1,
                              "t": now if now is not None else time.time()}
        return warnings

    def clear(self, kind: str | None = None) -> None:
        if kind is None:
            self.samples.clear()
        elif kind in KINDS:
            self.samples.pop(kind, None)
        else:
            raise CalibrationError(f"Unknown sample {kind!r}")

    def values(self, kind: str) -> list[int] | None:
        s = self.samples.get(kind)
        return list(s["values"]) if s else None

    def to_dict(self) -> dict:
        return {k: dict(v) for k, v in self.samples.items()}

    # ------------------------------------------------------------------- plan
    def plan(self, line_ref: list[float], cliff_ref: list[float]) -> dict:
        """Work out new thresholds from the samples, given the ones saved now.

        Returns {"line": ref | None, "cliff": ref | None, "skipped": [...], "warnings": [...]}.
        Raises CalibrationError if the samples can't give a safe threshold."""
        floor, line, dark, air = (self.values(k) for k in KINDS)
        new_line = new_cliff = None
        skipped, warnings = [], []

        # ---- line threshold: halfway between the darkest floor and the tape
        if floor and line:
            for i in range(3):
                gap = floor[i] - line[i]
                if gap < 0:
                    raise CalibrationError(
                        f"The tape reads brighter than the floor on the {NAMES[i]} sensor "
                        f"(floor {floor[i]}, line {line[i]}). Line following needs dark tape on a lighter floor.")
                if gap < LINE_MIN_GAP:
                    raise CalibrationError(
                        f"The {NAMES[i]} sensor can't tell the tape from the floor "
                        f"(floor {floor[i]}, line {line[i]}). If the tape is narrow, put it under the "
                        f"{NAMES[i]} sensor and tap Line again (samples add up), or use darker tape.")
            new_line = [round((f + l) / 2) for f, l in zip(floor, line)]
        elif line:
            skipped.append("line: take a Floor sample too")
        elif floor:
            skipped.append("line: take a Line sample (tape under the sensors) to calibrate line following")

        # ---- edge threshold: halfway between air and the darkest ground it drives on
        if air:
            grounds = [s for s in (floor, dark) if s] or ([line] if line else [])
            if grounds:
                darkest = [min(vals) for vals in zip(*grounds)]
                for i in range(3):
                    if darkest[i] - air[i] < EDGE_MIN_GAP:
                        raise CalibrationError(
                            f"On the {NAMES[i]} sensor the darkest ground reads almost like thin air "
                            f"(ground {darkest[i]}, air {air[i]}). Retake Air holding the car higher; "
                            "if it stays like this, an edge can't be told apart on this surface - "
                            "turn the edge guard off here.")
                new_cliff = [round((a + g) / 2) for a, g in zip(air, darkest)]
            else:
                new_cliff = [a + EDGE_MIN_GAP for a in air]
                warnings.append("No ground sample, so the edge threshold sits just above air. "
                                "Take Floor and Dark samples for a better one.")
        elif dark:
            skipped.append("edge: take an Air sample (car held up) to calibrate the edge guard")
        elif floor or line:
            skipped.append("edge: take Dark + Air samples to calibrate the edge guard")

        if new_line is None and new_cliff is None:
            missing = "; ".join(skipped) or "take Floor + Line for line following, Dark + Air for the edge guard"
            raise CalibrationError(f"Nothing to save yet - {missing}.")

        # ---- check the result against every ground sample with the thresholds that will apply
        cliff = new_cliff or [float(v) for v in cliff_ref]
        lref = new_line or [float(v) for v in line_ref]
        for kind, vals in (("floor", floor), ("dark", dark)):
            if not vals:
                continue
            edge = [NAMES[i] for i in range(3) if vals[i] <= cliff[i]]
            if edge:
                warnings.append(f"The {kind} sample reads as an EDGE on the {', '.join(edge)} sensor "
                                f"(sample {_fmt(vals)}, edge threshold {_fmt(cliff)}): the car would refuse "
                                "to drive there. Take an Air sample and save again.")
        if dark and new_line:
            seen = [NAMES[i] for i in range(3) if dark[i] <= lref[i]]
            if seen:
                warnings.append(f"The dark ground reads as tape on the {', '.join(seen)} sensor, "
                                "so line following would follow it too.")
        return {"line": new_line, "cliff": new_cliff, "skipped": skipped, "warnings": warnings}
