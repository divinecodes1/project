"""Scout agent: explore autonomously, observe, photograph highlights, report back.

The Scout runs the Explore behaviour (all safety layers stay active) and every
`scout_interval` seconds takes a look: Azure Vision describes the scene when it is
configured, otherwise the on-car SSD-MobileNet detector lists objects. New things
(objects or captions it hasn't seen before) are spoken and photographed. When the
time is up - or the driver, battery or safety system ends the run - it stops and
gives a spoken summary.
"""
from __future__ import annotations

import logging
import re
import threading
import time

import cv2

from . import system

log = logging.getLogger(__name__)
STOPWORDS = {"a", "an", "the", "of", "on", "in", "with", "and", "is", "are", "to", "at", "near", "next",
             "front", "room", "image", "picture", "view", "close", "up", "some", "two", "three", "white",
             "black", "blue", "red", "green", "brown", "grey", "gray", "small", "large", "wooden"}


def _nouns(caption: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", caption.lower()) if len(w) > 2 and w not in STOPWORDS}


class Scout:
    def __init__(self, brain, camera, perception, azure, speech, store, gps=None) -> None:
        self.brain, self.camera, self.perception = brain, camera, perception
        self.azure, self.speech, self.store, self.gps = azure, speech, store, gps
        self.state = "idle"             # idle | exploring | done
        self.started = 0.0
        self.until = 0.0
        self.observations: list[dict] = []
        self.report = ""
        self._seen: set[str] = set()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # stop() (API / agent thread) and the scout thread can both end a run at the same moment
        self._lock = threading.RLock()

    # ------------------------------------------------------------- control
    def start(self, minutes: float | None = None) -> str:
        if self.brain.estop:
            raise RuntimeError("Release the emergency stop first")
        with self._lock:
            if self.state == "exploring":
                return "I'm already exploring."
            try:
                minutes = float(minutes or self.store.s.scout_minutes)
            except (TypeError, ValueError):
                minutes = float(self.store.s.scout_minutes)
            if minutes != minutes:                # NaN
                minutes = float(self.store.s.scout_minutes)
            minutes = max(0.5, min(30.0, minutes))
            self.brain.set_mode("avoid")          # raises RuntimeError if E-stop/battery forbid autopilot
            self.state, self.observations, self.report, self._seen = "exploring", [], "", set()
            self.started = time.monotonic()
            self.until = self.started + minutes * 60
            self._stop.set()                      # an earlier run's thread may still be winding down
            self._stop = threading.Event()        # one token per run, so it can't be revived by clear()
            self._thread = threading.Thread(target=self._run, args=(self._stop,), name="scout", daemon=True)
            self._thread.start()
        self.brain.event(f"Scout mission started: exploring for {minutes:g} minutes.", say=True, urgent=True)
        return f"Scout mission started for {minutes:g} minutes."

    def stop(self, reason: str = "stopped") -> None:
        if self.state == "exploring":
            self._stop.set()
            self._finish(reason)

    # ------------------------------------------------------------- loop
    def _run(self, run: threading.Event | None = None) -> None:
        run = run or self._stop
        interval = max(1.0, float(self.store.s.scout_interval or 0))
        next_look = time.monotonic() + 3.0
        while not run.is_set():
            now = time.monotonic()
            if self.brain.mode.name != "avoid":
                self._finish("interrupted", run)
                return
            if now >= self.until:
                self._finish("time up", run)
                return
            if now >= next_look:
                next_look = now + interval
                try:
                    self.observe()
                except Exception as exc:  # noqa: BLE001
                    log.warning("scout observation failed: %s", exc)
            time.sleep(0.2)

    def observe(self) -> dict | None:
        jpeg = self.camera.jpeg_for_ai(640)
        if jpeg is None:
            return None
        obs = {"t": time.time(), "caption": None, "objects": [], "text": [], "photo": None, "source": "on-car"}
        fix = self.gps.current() if self.gps else None
        if fix:
            obs["lat"], obs["lon"] = round(fix.lat, 6), round(fix.lon, 6)
        cfg = self.store.s
        if self.azure and cfg.cloud_vision and self.azure.vision_ready():
            try:
                res = self.azure.analyze(jpeg)
                obs.update(caption=res.get("caption"), objects=[o["label"] for o in res.get("objects", [])],
                           text=res.get("text", []), source="azure")
            except Exception as exc:  # noqa: BLE001
                log.info("Azure Vision unavailable during scout (%s); using on-car detector", exc)
        if obs["source"] == "on-car" and self.perception:
            obs["objects"] = sorted({d.label for d in self.perception.fresh_objects(2.0)})
        new = (set(obs["objects"]) | (_nouns(obs["caption"]) if obs["caption"] else set())) - self._seen
        interesting = bool(new) and (obs["caption"] or obs["objects"])
        self._seen |= new
        if interesting:
            frame = self.camera.snapshot()
            if frame is not None:
                obs["photo"] = system.save_photo(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
            what = obs["caption"] or ("a " + ", a ".join(obs["objects"][:3]))
            self.brain.event(f"Scout: I found {what}.", say=True, urgent=True, key="scout")
        obs["new"] = sorted(new)
        self.observations.append(obs)         # list.append is atomic; readers snapshot with list()/slices
        return obs

    def _finish(self, reason: str, run: threading.Event | None = None) -> None:
        # Held for the whole report so it is produced exactly once, and a concurrent stop() only
        # returns once the report exists.
        with self._lock:
            if self.state != "exploring" or (run is not None and run is not self._stop):
                return                            # already finished, or a stale thread from an earlier run
            self.state = "done"
            try:
                if self.brain.mode.name == "avoid":
                    self.brain.set_mode("manual")
            finally:
                minutes = (time.monotonic() - self.started) / 60
                observations = list(self.observations)
                highlights = [o["caption"] or ", ".join(o["objects"][:3]) for o in observations if o.get("photo")]
                if highlights:
                    body = "Highlights: " + "; ".join(h for h in highlights[:5] if h) + "."
                elif observations:
                    body = "I didn't find anything new."
                else:
                    body = "I didn't get a chance to look around."
                photos = sum(1 for o in observations if o.get("photo"))
                report = self.report = (f"Exploration {reason} after {minutes:.1f} minutes. I made "
                                        f"{len(observations)} observations and took {photos} "
                                        f"photo{'s' if photos != 1 else ''}. {body}")
        self.brain.event(report, say=True, urgent=True, key="scout-report")

    def status(self) -> dict:
        left = max(0, round(self.until - time.monotonic())) if self.state == "exploring" else 0
        return {"state": self.state, "seconds_left": left, "observations": self.observations[-20:],
                "report": self.report}
