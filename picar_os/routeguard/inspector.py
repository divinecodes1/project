"""StopLine Inspector: the RouteGuard event and frame log (proposal sections 4, 10 and 11).

Every mission event goes to <base>/<session>/events.jsonl with its image, tracks, sensors, state,
mode and model versions; decision events carry the frozen DecisionRequest so all three modes can
be replayed on identical packets. Detector frames go to frames.jsonl for the track-filter
evaluation. Logging must never stop the car, so every write is wrapped: on error we log and
carry on. Thread-safe (camera thread writes frames, control loop writes events).

On the car (background=True) log() and log_frame() only enqueue: the JPEG encode and the SD-card
writes run on a writer thread, because the control loop calls them while holding the brain lock,
and a slow write would otherwise delay the stop command and any E-STOP queued behind that lock.
A full queue drops the entry (counted and logged) instead of blocking. Offline tools and tests use
the synchronous default.
"""
from __future__ import annotations

import json
import logging
import queue
import threading
import time
import uuid
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Callable

from .contract import DATA_DIR, EventRecord

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def new_session_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]


class Inspector:
    def __init__(self, base_dir: str | Path = DATA_DIR, session_id: str | None = None,
                 jpeg_source: Callable[[], bytes | None] | None = None, background: bool = False,
                 max_queue: int = 2000) -> None:
        base = Path(base_dir)
        self.session_id = session_id or new_session_id()
        self.dir = (base if base.is_absolute() else PROJECT_ROOT / base) / self.session_id
        self.events_path = self.dir / "events.jsonl"
        self.frames_path = self.dir / "frames.jsonl"
        self.jpeg_source = jpeg_source
        self.background = background
        self.dropped = 0
        self._lock = threading.Lock()
        self._n = 0
        self._q: queue.Queue = queue.Queue(maxsize=max_queue)
        self._thread: threading.Thread | None = None

    def log(self, record: EventRecord) -> EventRecord | None:
        """Append one event (and its JPEG, if a source is set). Never raises. In background mode the
        record is returned at once and the writer fills in session_id and image_path."""
        if self.background:
            return record if self._put((self._write_event, record)) else None
        return self._write_event(record)

    def log_frame(self, frame: int, t_mono: float, detections: list) -> None:
        """One detector frame in the contract's frames.jsonl format. Never raises."""
        try:
            dets = [asdict(d) if is_dataclass(d) else dict(d) for d in detections]
            line = json.dumps({"session_id": self.session_id, "frame": int(frame),
                               "t_mono": float(t_mono), "detections": dets})
        except Exception:   # noqa: BLE001
            log.exception("inspector: frame not logged")
            return
        if self.background:
            self._put((self._write_frame, line))
        else:
            self._write_frame(line)

    def flush(self, timeout: float = 2.0) -> bool:
        """Wait until everything queued so far is on disk (for readers of the live session)."""
        deadline = time.monotonic() + timeout
        with self._q.all_tasks_done:
            while self._q.unfinished_tasks:
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                self._q.all_tasks_done.wait(left)
        return True

    def close(self) -> None:
        """Let the writer exit once it has drained the queue (does not wait for it)."""
        if self._thread is not None:
            try:
                self._q.put_nowait(None)
            except queue.Full:
                log.warning("inspector: queue full at close; the writer keeps draining")

    # ------------------------------------------------------------ writers
    def _put(self, item: tuple) -> bool:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="routeguard-inspector", daemon=True)
            self._thread.start()
        try:
            self._q.put_nowait(item)
            return True
        except queue.Full:
            self.dropped += 1
            log.warning("inspector: queue full, entry dropped (%d so far)", self.dropped)
            return False

    def _run(self) -> None:
        while True:
            item = self._q.get()
            try:
                if item is None:
                    return
                fn, arg = item
                fn(arg)
            except Exception:   # noqa: BLE001 - one bad entry never kills the writer
                log.exception("inspector: writer error")
            finally:
                self._q.task_done()

    def _write_event(self, record: EventRecord) -> EventRecord | None:
        try:
            with self._lock:
                self.dir.mkdir(parents=True, exist_ok=True)
                self._n += 1
                record.session_id = record.session_id or self.session_id
                if self.jpeg_source is not None and record.image_path is None:
                    jpeg = self._grab()
                    if jpeg:
                        rel = f"images/{self._n:05d}.jpg"
                        (self.dir / "images").mkdir(exist_ok=True)
                        (self.dir / rel).write_bytes(jpeg)
                        record.image_path = rel
                with self.events_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record.to_dict(), default=str) + "\n")
            return record
        except Exception:   # noqa: BLE001 - the log must never stop the mission
            log.exception("inspector: event not logged")
            return None

    def _write_frame(self, line: str) -> None:
        try:
            with self._lock:
                self.dir.mkdir(parents=True, exist_ok=True)
                with self.frames_path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
        except Exception:   # noqa: BLE001
            log.exception("inspector: frame not logged")

    def _grab(self) -> bytes | None:
        try:
            return self.jpeg_source() if self.jpeg_source else None
        except Exception:   # noqa: BLE001 - a camera hiccup must not lose the event itself
            log.exception("inspector: no image for event")
            return None


def load_events(path: str | Path) -> list[EventRecord]:
    """Read an events.jsonl back; skips lines that do not parse."""
    names = EventRecord.__dataclass_fields__.keys()
    out: list[EventRecord] = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            d = json.loads(line)
            out.append(EventRecord(**{k: d[k] for k in names if k in d}))
        except (ValueError, TypeError) as e:
            log.warning("%s:%d skipped (%s)", path, i, e)
    return out
