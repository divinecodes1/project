"""Camera capture threads: grab frames and publish them as MJPEG.

The car has two cameras (fitted 2026-11-15):
  front  Raspberry Pi AI Camera (Sony IMX500): driving, perception, the AI's eyes
  rear   OV5647: rear view in the app; runs only while someone watches it

Cameras are picked by sensor model, not by index, so a change in start-up
order can never swap them. Perception runs in its own thread (perception.py)
on the newest front frame; the UI draws detections as an AR overlay, so the
video itself stays clean.

The IMX500 runs either the stock SSD-MobileNet (COCO) or the RouteGuard YOLO
export (models/routeguard, setting rg_detector). For RouteGuard every box down
to the contract's MIN_THRESHOLD is kept in `ai_raw`, because the track filter
applies the per-class thresholds; `ai_detections` stays the overlay/perception
list at `ai_threshold`. Loading a network takes 32-45 s (measured), so the
model is chosen at start-up and a mission's SELF_CHECK waits for it.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .routeguard.contract import CLASSES, MIN_THRESHOLD, MODEL_LABELS, MODEL_RPK, THRESHOLDS_JSON

log = logging.getLogger(__name__)

FRONT_SENSOR = "imx500"
# Object detection that runs on the IMX500 AI Camera itself (no CPU load, ~20-30 fps)
AI_MODEL = "/usr/share/imx500-models/imx500_network_ssd_mobilenetv2_fpnlite_320x320_pp.rpk"
AI_LABELS = Path(__file__).resolve().parent.parent / "models" / "coco_labels_90.txt"
REAR_SENSOR = "ov5647"
IDLE_STOP_S = 5.0          # on-demand camera: stop streaming this long after the last viewer
FRAME_STALE_S = 2.0        # a streaming camera's newest frame older than this is not handed out
MAX_CAPTURE_FAILS = 6      # consecutive capture errors (~3 s) before the camera is closed and reopened
REOPEN_S = 10.0            # wait between attempts to (re)open a missing or lost camera
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def select_ai_model(rg_detector: str, stock_enabled: bool = True, root: Path = PROJECT_ROOT,
                    stock_model: str = AI_MODEL) -> dict:
    """Which IMX500 network to load: {model, labels, kind, source, detector_version, note}.

    rg_detector == "routeguard" loads models/routeguard/network.rpk + labels.txt (YOLO export).
    Missing files or labels that differ from the contract's CLASSES fall back to the stock SSD
    with `note` set, so the console and SELF_CHECK can flag it instead of running a wrong model.
    """
    stock = {"model": stock_model if stock_enabled and Path(stock_model).exists() else None,
             "labels": str(AI_LABELS), "kind": "ssd", "source": "stock",
             "detector_version": "stock:" + Path(stock_model).stem, "note": None}
    if rg_detector != "routeguard":
        return stock
    rpk, labels = root / MODEL_RPK, root / MODEL_LABELS
    problem = None
    if not rpk.exists():
        problem = f"{MODEL_RPK} not found"
    elif not labels.exists():
        problem = f"{MODEL_LABELS} not found"
    else:
        names = [ln.strip() for ln in labels.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if names != list(CLASSES):
            problem = f"{MODEL_LABELS} is {names}, expected {list(CLASSES)}"
    if problem:
        # stock model regardless of ai_camera_detection: the operator asked for on-sensor detection
        stock["model"] = stock_model if Path(stock_model).exists() else None
        return {**stock, "note": f"RouteGuard model not loaded ({problem}); using the stock model"}
    version = "routeguard:" + rpk.stem
    try:
        version = str(json.loads((root / THRESHOLDS_JSON).read_text(encoding="utf-8"))
                      .get("detector_version") or version)
    except (OSError, ValueError, AttributeError):
        pass
    return {"model": str(rpk), "labels": str(labels), "kind": "yolo", "source": "routeguard",
            "detector_version": version, "note": None}


def pick_index(infos: list[dict], model: str | None) -> int | None:
    """Index of the first camera whose sensor model matches (Picamera2.global_camera_info())."""
    if not model:
        return 0 if infos else None
    for c in infos:
        if str(c.get("Model", "")).lower() == model.lower():
            return int(c.get("Num", infos.index(c)))
    return None


def _placeholder(text: str, size=(640, 480)) -> bytes:
    img = np.zeros((size[1], size[0], 3), np.uint8)
    img[:] = (34, 26, 22)
    cv2.putText(img, text, (30, size[1] // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
    return cv2.imencode(".jpg", img)[1].tobytes()


class Camera:
    def __init__(self, width=640, height=480, fps=20, quality=70,
                 hflip=False, vflip=False, simulate=False, sensor: str | None = None,
                 name: str = "front", on_demand: bool = False,
                 wb_fn: Callable[[], tuple[float, float] | None] | None = None,
                 ai_model: str | None = None, ai_threshold: float = 0.45,
                 ai_labels: str | Path | None = None, ai_kind: str = "ssd", ai_source: str = "stock",
                 detector_version: str = "", ai_note: str | None = None) -> None:
        self.size = (width, height)
        self.fps = fps
        self.quality = quality
        self.hflip, self.vflip = hflip, vflip
        self.simulate = simulate
        self.sensor = sensor          # sensor model to open, e.g. "imx500"; None = first camera
        self.name = name
        self.on_demand = on_demand    # only stream while watched / asked for a frame
        self.wb_fn = wb_fn            # -> (red, blue) fixed colour gains, or None for auto white balance
        self._wb_applied: object = "unset"
        self._streaming = False
        self._demand_t = -1e9

        self.available = False
        self.error: str | None = None
        self.fps_measured = 0.0
        self._jpeg = _placeholder("Starting camera...", self.size)
        self._frame: np.ndarray | None = None
        self._frame_seq = 0
        self._frame_t = 0.0                   # monotonic time of the newest captured frame (0 = none yet)
        self._seq = 0
        self._cond = threading.Condition()
        self._running = False
        self._thread: threading.Thread | None = None
        self._picam = None
        self.viewers = 0
        self._viewers_lock = threading.Lock()
        # on-sensor AI (IMX500): detections arrive in each frame's metadata
        self.ai_model = ai_model
        self.ai_threshold = ai_threshold
        self.imx500 = None
        self.ai_ok = False
        self.ai_error: str | None = None
        self.ai_detections: list[tuple[str, float, tuple[float, float, float, float]]] = []
        self.ai_t = 0.0
        self.ai_hz = 0.0
        self._ai_n, self._ai_t0 = 0, time.monotonic()
        self._ai_labels: list[str] = []
        self._ai_intr = None                  # intrinsics set here for YOLO exports (else the .rpk's own)
        self.ai_top: tuple[str, float] | None = None    # strongest raw detection, for diagnostics
        self.ai_labels_path = Path(ai_labels) if ai_labels else AI_LABELS
        self.ai_kind = ai_kind                # "ssd" (stock) | "yolo" (Ultralytics IMX export)
        self.ai_source = ai_source            # "stock" | "routeguard"
        self.ai_note = ai_note                # set when a requested model could not be loaded
        self.detector_version = detector_version
        # every box >= the contract floor, for the RouteGuard track filter: (seq, t, [(label, score, box)])
        self.ai_floor = MIN_THRESHOLD
        self.ai_raw: tuple[int, float, list[tuple[str, float, tuple[float, float, float, float]]]] = (0, 0.0, [])

    # --------------------------------------------------------------- lifecycle
    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        self._close()

    def _close(self) -> None:
        """Release the camera (stop and close are attempted separately, so a failing stop still closes)."""
        cam, self._picam = self._picam, None
        self._streaming = False
        self.fps_measured = 0.0
        if cam is None:
            return
        for fn in (cam.stop, cam.close):
            try:
                fn()
            except Exception:  # noqa: BLE001 - the device may already be gone
                pass

    def _open(self) -> None:
        from libcamera import Transform
        from picamera2 import Picamera2

        infos = Picamera2.global_camera_info()
        index = pick_index(infos, self.sensor)
        if index is None:
            found = ", ".join(str(c.get("Model")) for c in infos) or "none"
            raise RuntimeError(f"no {self.sensor} camera connected (found: {found})")
        if self.ai_model:
            self._open_ai(index)
        cam = Picamera2(index)
        try:
            config = cam.create_video_configuration(
                main={"size": self.size, "format": "RGB888"},  # numpy array in BGR order
                transform=Transform(hflip=int(self.hflip), vflip=int(self.vflip)),
                controls={"FrameRate": self.fps},
            )
            cam.configure(config)
        except Exception:
            try:
                cam.close()                   # don't leak the device: the next open would find it busy
            except Exception:  # noqa: BLE001
                pass
            raise
        self._picam = cam
        if not self.on_demand:
            self._start_stream()
        log.info("%s camera: %s (camera %d)", self.name, infos[index].get("Model"), index)

    def _open_ai(self, index: int) -> None:
        """Load a neural network onto the IMX500 (must happen before Picamera2 opens it)."""
        try:
            from picamera2.devices import IMX500
            imx = IMX500(self.ai_model)
            if imx.camera_num != index:
                raise RuntimeError(f"IMX500 is camera {imx.camera_num}, expected {index}")
            if self.ai_kind == "yolo":
                # Ultralytics IMX exports: boxes in input pixels, x first. A bare .rpk may carry no
                # intrinsics, so set the two flags explicitly (course tip: "boxes in the wrong place").
                from picamera2.devices.imx500 import NetworkIntrinsics
                intr = imx.network_intrinsics or NetworkIntrinsics()
                intr.task = "object detection"
                intr.bbox_normalization = True
                intr.bbox_order = "xy"
                intr.update_with_defaults()
                self._ai_intr = intr          # IMX500.network_intrinsics is read-only (and may be None)
            self._ai_labels = [ln.strip() for ln in self.ai_labels_path.read_text().splitlines()
                               if ln.strip() or self.ai_kind == "ssd"]
            self.imx500 = imx
            log.info("%s camera: on-sensor detection with %s", self.name, Path(self.ai_model).name)
        except Exception as exc:  # noqa: BLE001 - fall back to CPU detection
            self.ai_error = str(exc)
            self.imx500 = None
            log.warning("%s camera: on-sensor AI unavailable (%s); using CPU detection", self.name, exc)

    def _parse_ai(self, metadata: dict) -> None:
        """Decode SSD outputs from frame metadata into normalised (label, score, box) tuples."""
        imx = self.imx500
        outputs = imx.get_outputs(metadata, add_batch=True)
        if outputs is None:
            return                          # no new inference result with this frame
        boxes, scores, classes = outputs[0][0], outputs[1][0], outputs[2][0]
        intr = self._ai_intr or imx.network_intrinsics
        if intr is not None and intr.bbox_normalization:
            boxes = boxes / imx.get_input_size()[1]
        if intr is not None and intr.bbox_order == "xy":
            boxes = boxes[:, [1, 0, 3, 2]]
        w, h = self.size
        dets, raw = [], []
        if len(scores):
            k = int(np.argmax(scores))
            j = int(classes[k])
            x, y, bw, bh = imx.convert_inference_coords(tuple(float(v) for v in boxes[k]), metadata, self._picam)
            self.ai_top = (self._ai_labels[j] if 0 <= j < len(self._ai_labels) else str(j), round(float(scores[k]), 2),
                           [round(x / w, 2), round(y / h, 2), round((x + bw) / w, 2), round((y + bh) / h, 2)])
        for box, score, cls in zip(boxes, scores, classes):
            if float(score) < min(self.ai_threshold, self.ai_floor):
                continue
            x, y, bw, bh = imx.convert_inference_coords(tuple(float(v) for v in box), metadata, self._picam)
            x0, y0 = max(0.0, x / w), max(0.0, y / h)
            x1, y1 = min(1.0, (x + bw) / w), min(1.0, (y + bh) / h)
            if x1 <= x0 or y1 <= y0:
                continue
            i = int(cls)
            label = self._ai_labels[i] if 0 <= i < len(self._ai_labels) else str(i)
            if label in ("-", ""):
                continue
            det = (label, float(score), (x0, y0, x1, y1))
            if det[1] >= self.ai_floor:
                raw.append(det)
            if det[1] >= self.ai_threshold:
                dets.append(det)
        self.ai_detections, self.ai_t = dets, time.monotonic()
        self.ai_raw = (self.ai_raw[0] + 1, self.ai_t, raw)     # one tuple swap: readers never see a mix
        self.ai_ok = True
        self._ai_n += 1
        if self.ai_t - self._ai_t0 >= 2:
            self.ai_hz = round(self._ai_n / (self.ai_t - self._ai_t0), 1)
            self._ai_n, self._ai_t0 = 0, self.ai_t

    def _capture(self) -> np.ndarray:
        if self.imx500 is None:
            return self._picam.capture_array("main")
        req = self._picam.capture_request()
        try:
            frame = req.make_array("main")
            metadata = req.get_metadata()
        finally:
            req.release()
        try:
            self._parse_ai(metadata)
        except Exception as exc:  # noqa: BLE001 - never lose video because of the AI
            self.ai_error = str(exc)
            log.debug("IMX500 decode failed: %s", exc)
        return frame

    # ---- on-demand streaming (the rear camera only runs while it is watched)
    def _wanted(self) -> bool:
        return not self.on_demand or self.viewers > 0 or time.monotonic() - self._demand_t < IDLE_STOP_S

    def _start_stream(self) -> None:
        if not self._streaming:
            self._picam.start()
            self._streaming = True
            self._wb_applied = "unset"

    def _stop_stream(self) -> None:
        if self._streaming:
            self._picam.stop()
            self._streaming = False
            self.fps_measured = 0.0

    def _apply_wb(self) -> None:
        """Fixed colour gains for modules the stock tuning gets wrong (the rear OV5647 comes out blue)."""
        if self.wb_fn is None:
            return
        gains = self.wb_fn()
        if gains == self._wb_applied:
            return
        try:
            if gains is None:
                self._picam.set_controls({"AwbEnable": True})
            else:
                self._picam.set_controls({"AwbEnable": False, "ColourGains": (float(gains[0]), float(gains[1]))})
            self._wb_applied = gains
        except Exception as exc:  # noqa: BLE001
            log.warning("%s camera: could not set white balance: %s", self.name, exc)
            self._wb_applied = gains

    def _try_open(self) -> bool:
        try:
            self._open()
        except Exception as exc:  # noqa: BLE001
            self.error = str(exc)
            self._close()
            log.warning("%s camera unavailable: %s", self.name, exc)
            return False
        self.available, self.error = True, None
        return True

    def _run(self) -> None:
        if not self.simulate:
            self._try_open()
        what = "camera" if self.name == "front" else f"{self.name} camera"
        if not self.available:
            self._publish_jpeg(_placeholder(f"Simulation - no {what}" if self.simulate else f"No {what}", self.size))

        frames, t0 = 0, time.monotonic()
        fails, retry_t = 0, time.monotonic() + REOPEN_S
        while self._running:
            if not self.available:
                # a camera that was missing at boot or lost while driving (loose ribbon cable,
                # libcamera error) is reopened periodically instead of staying dark until a restart
                if not self.simulate and time.monotonic() >= retry_t:
                    retry_t = time.monotonic() + REOPEN_S
                    if self._try_open():
                        log.info("%s camera reconnected", self.name)
                        fails = 0
                        continue
                time.sleep(0.5)
                continue
            try:
                if not self._wanted():
                    self._stop_stream()
                    time.sleep(0.1)
                    continue
                self._start_stream()
                self._apply_wb()
                frame = self._capture()
                if frame is None:
                    raise RuntimeError("camera returned no frame")
            except Exception as exc:  # noqa: BLE001
                self.error = str(exc)
                fails += 1
                log.error("%s capture failed (%d): %s", self.name, fails, exc)
                if fails >= MAX_CAPTURE_FAILS:
                    log.error("%s camera lost; closing it and retrying every %.0f s", self.name, REOPEN_S)
                    self.available = False
                    self._close()
                    self._publish_jpeg(_placeholder(f"{what.capitalize()} lost - reconnecting", self.size))
                    fails, retry_t = 0, time.monotonic() + REOPEN_S
                else:
                    time.sleep(0.5)
                continue
            fails = 0
            self._frame = frame
            self._frame_t = time.monotonic()
            self._frame_seq += 1
            if self.viewers > 0:          # JPEG encoding is the costly part - only when watched
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
                if ok:
                    self._publish_jpeg(buf.tobytes())
            if self.viewers == 0:
                time.sleep(0.08)          # nobody watching: ~10 fps is plenty for perception
            frames += 1
            if time.monotonic() - t0 >= 2:
                self.fps_measured = round(frames / (time.monotonic() - t0), 1)
                frames, t0 = 0, time.monotonic()

    def _publish_jpeg(self, data: bytes) -> None:
        with self._cond:
            self._jpeg = data
            self._seq += 1
            self._cond.notify_all()

    # -------------------------------------------------------------- consumers
    def _demand(self, wait: float = 2.0) -> None:
        """Keep an on-demand camera running; if it was stopped, wait for fresh, settled frames."""
        was_on = self._streaming
        self._demand_t = time.monotonic()
        if not self.on_demand or not self.available or self._thread is None:
            return
        target = self._frame_seq + (1 if was_on else 6)   # a few frames lets exposure settle after start
        deadline = time.monotonic() + wait
        while self._frame_seq < target and time.monotonic() < deadline:
            self._demand_t = time.monotonic()  # still wanted while we wait
            time.sleep(0.02)
        self._demand_t = time.monotonic()      # the idle timer starts after the frame is delivered

    def latest_jpeg(self) -> bytes:
        if self.viewers == 0:
            self._demand()
            frame = self._frame
            if frame is not None and not self._stale():   # nobody streaming: encode on demand
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
                if ok:
                    return buf.tobytes()
        return self._jpeg

    def frame_age(self) -> float | None:
        """Seconds since the newest captured frame, or None if none was captured yet."""
        return time.monotonic() - self._frame_t if self._frame_t else None

    def _stale(self) -> bool:
        """True when a camera that should be delivering frames has not done so for FRAME_STALE_S
        (capture errors, camera lost): its last frame must not be shown to the AI as "now"."""
        if not self._frame_t:
            return False                      # no live capture yet (simulation / frame set directly)
        if not self.available:
            return True
        return time.monotonic() - self._frame_t > FRAME_STALE_S

    def snapshot(self) -> np.ndarray | None:
        """Newest raw frame (BGR), or None without a camera or when the newest frame is stale."""
        self._demand()
        frame = self._frame
        if frame is None or self._stale():
            return None
        return frame.copy()

    def status(self) -> dict:
        age = self.frame_age()
        return {"available": self.available, "fps": self.fps_measured, "error": self.error,
                "frame_age": round(age, 2) if age is not None else None, "stale": self._stale(),
                "ai": {"model": Path(self.ai_model).stem if self.ai_model else None, "ok": self.ai_ok,
                       "hz": self.ai_hz, "error": self.ai_error, "top": self.ai_top,
                       "source": self.ai_source, "kind": self.ai_kind, "version": self.detector_version,
                       "note": self.ai_note} if self.ai_model else None,
                "streaming": self._streaming if self.on_demand else self.available, "sensor": self.sensor}

    def frame_with_seq(self) -> tuple[int, np.ndarray | None]:
        return self._frame_seq, self._frame

    def jpeg_for_ai(self, width: int = 512, quality: int = 75) -> bytes | None:
        """Down-scaled JPEG of the newest frame, sized for a vision model."""
        frame = self.snapshot()
        if frame is None:
            return None
        h, w = frame.shape[:2]
        if w <= 0 or h <= 0 or width <= 0:
            return None
        small = cv2.resize(frame, (width, max(1, int(h * width / w))))
        return cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()

    def mjpeg(self):
        """Generator yielding multipart MJPEG chunks for a streaming response."""
        with self._viewers_lock:
            self.viewers += 1
        try:
            seq = -1
            while True:
                with self._cond:
                    self._cond.wait_for(lambda: self._seq != seq, timeout=1.0)
                    seq, data = self._seq, self._jpeg
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                       + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
        finally:                       # client disconnected (GeneratorExit)
            with self._viewers_lock:
                self.viewers -= 1
