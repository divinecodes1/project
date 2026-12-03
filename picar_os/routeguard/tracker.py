"""RouteGuard track filter (proposal sections 7 and 9).

Single-frame detections blink; the car must not start or stop on a blink. Detections of the same
class are matched across frames by IoU, a track is confirmed after k hits in the last n frames and
dropped after `drop_after` consecutive misses. Only confirmed tracks leave this module, so only
they can change the mission state. A confirmed track stays confirmed through short misses (that
is what `drop_after` is for). Pure Python, no camera imports: it runs the same on the Pi, on a
laptop replaying frames.jsonl, and in tests.
"""
from __future__ import annotations

import json
import logging
import math
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path

from .contract import CLASSES, MIN_THRESHOLD, RawDetection, TrackerConfig, TrackSummary, iou

log = logging.getLogger(__name__)

DEFAULT_THRESHOLD = 0.5


def frames_for(seconds: float, fps: float) -> int:
    """Frame count covering `seconds` at `fps` (at least 1)."""
    return max(1, round(seconds * fps))


def rescale(cfg: TrackerConfig, fps: float) -> TrackerConfig:
    """Same time windows at a new frame rate (section 9: "frame counts converted so the time
    windows stay the same"), e.g. 3-of-5 / drop 8 at 23 fps -> windows of 217 ms / 348 ms."""
    n = frames_for(cfg.confirm_n / cfg.fps, fps)
    k = min(n, max(1, round(cfg.confirm_k * n / cfg.confirm_n)))
    return replace(cfg, fps=fps, confirm_n=n, confirm_k=k,
                   drop_after=frames_for(cfg.drop_after / cfg.fps, fps),
                   thresholds=dict(cfg.thresholds))


def load_thresholds(path: str | Path) -> tuple[str, dict[str, float]]:
    """(detector_version, {class: threshold}) from a THRESHOLDS_JSON file. Missing or broken file
    -> ("unknown", defaults). Values are floored at MIN_THRESHOLD whatever the file says. A value
    that is not finite or >= 1 would silently switch a class off (no score reaches it), so it makes
    the whole file "broken": version "unknown" fails the SELF_CHECK calibration check."""
    out = {c: DEFAULT_THRESHOLD for c in CLASSES}
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        version = str(d.get("detector_version", "unknown"))
        for c, v in dict(d.get("thresholds", {})).items():
            if c in out:
                v = float(v)
                if not math.isfinite(v) or v >= 1.0:
                    raise ValueError(f"threshold {v} for {c} would disable the class")
                out[c] = max(MIN_THRESHOLD, v)
        return version, out
    except FileNotFoundError:
        log.warning("no thresholds file at %s - using defaults (%.2f)", path, DEFAULT_THRESHOLD)
    except (OSError, ValueError, TypeError, AttributeError) as e:
        log.warning("bad thresholds file %s (%s) - using defaults", path, e)
    return "unknown", {c: DEFAULT_THRESHOLD for c in CLASSES}   # never a half-read file


@dataclass
class _Track:
    track_id: int
    label: str
    score: float
    box: tuple[float, float, float, float]
    first_seen: float
    history: deque = field(default_factory=deque)   # True = hit, last confirm_n frames
    misses: int = 0
    confirmed: bool = False


class Tracker:
    def __init__(self, config: TrackerConfig | None = None,
                 route_region: tuple[float, float] = (0.25, 0.75)) -> None:
        self.config = config or TrackerConfig()
        self.route_region = route_region
        self.reset()

    def reset(self) -> None:
        self._tracks: list[_Track] = []
        self._next_id = 1

    def threshold(self, label: str) -> float:
        return max(MIN_THRESHOLD, float(self.config.thresholds.get(label, DEFAULT_THRESHOLD)))

    def update(self, detections: list[RawDetection], now: float) -> list[TrackSummary]:
        """Feed one detector frame; returns the confirmed tracks after it."""
        cfg = self.config
        dets = [d for d in detections if d.label in CLASSES and d.score >= self.threshold(d.label)]

        # greedy same-class matching, best IoU first
        pairs = sorted(((iou(t.box, d.box), ti, di) for ti, t in enumerate(self._tracks)
                        for di, d in enumerate(dets) if t.label == d.label),
                       key=lambda p: p[0], reverse=True)
        used_t: set[int] = set()
        used_d: set[int] = set()
        for v, ti, di in pairs:
            if v < cfg.match_iou:
                break
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            t, d = self._tracks[ti], dets[di]
            t.box, t.score, t.misses = tuple(d.box), d.score, 0
            self._push(t, True)

        for ti, t in enumerate(self._tracks):
            if ti not in used_t:
                t.misses += 1
                self._push(t, False)
        self._tracks = [t for t in self._tracks if t.misses < cfg.drop_after]

        for di, d in enumerate(dets):
            if di not in used_d:
                t = _Track(self._next_id, d.label, d.score, tuple(d.box), now)
                self._next_id += 1
                self._push(t, True)
                self._tracks.append(t)
        return [self._summary(t, now) for t in self._tracks if t.confirmed]

    def all_tracks(self, now: float) -> list[dict]:
        """Every live track, confirmed or not, for the console and debugging."""
        return [{**self._summary(t, now).__dict__, "confirmed": t.confirmed, "misses": t.misses}
                for t in self._tracks]

    def _push(self, t: _Track, hit: bool) -> None:
        t.history.append(hit)
        while len(t.history) > self.config.confirm_n:
            t.history.popleft()
        if sum(t.history) >= self.config.confirm_k:
            t.confirmed = True

    def _summary(self, t: _Track, now: float) -> TrackSummary:
        cx = (t.box[0] + t.box[2]) / 2
        lo, hi = self.route_region
        return TrackSummary(t.track_id, t.label, t.score, t.box, max(0.0, now - t.first_seen),
                            sum(t.history), lo <= cx <= hi)
