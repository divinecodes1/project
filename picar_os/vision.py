"""Lightweight OpenCV detectors used by the autonomous modes.

Each detector returns a ``Target`` (or None). Coordinates are normalised:
``x``/``y`` run from -1 (left/top) to 1 (right/bottom) relative to the image
centre, ``size`` is the target width as a fraction of the image width.
"""
from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass

import cv2
import numpy as np

log = logging.getLogger(__name__)

# HSV ranges (OpenCV hue is 0..179). Red wraps around, so it has two ranges.
# Tuned for the OV5647 indoors, where colours come out fairly dark
# (a yellow cushion measured H27 S100 V90). Orange keeps a high saturation
# floor because wooden floors sit at roughly H17 S66.
COLOR_RANGES: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "red":    [((0, 110, 60), (8, 255, 255)), ((170, 110, 60), (179, 255, 255))],
    "orange": [((9, 120, 80), (21, 255, 255))],
    "yellow": [((22, 80, 60), (34, 255, 255))],
    "green":  [((35, 70, 40), (85, 255, 255))],
    "blue":   [((95, 100, 40), (128, 255, 255))],
    "purple": [((129, 60, 40), (165, 255, 255))],
}

_NAME = "haarcascade_frontalface_default.xml"
FACE_MODEL_PATHS = [
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", _NAME),
    os.path.join(getattr(getattr(cv2, "data", None), "haarcascades", ""), _NAME),
    "/opt/vilib/" + _NAME,
    "/usr/share/opencv4/haarcascades/" + _NAME,
]

BOX_COLORS = {"face": (0, 220, 255), "color": (60, 255, 60)}


@dataclass
class Target:
    kind: str
    x: float
    y: float
    size: float
    box: tuple[int, int, int, int]  # pixel x, y, w, h in the full frame

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("box")
        return {k: round(v, 3) if isinstance(v, float) else v for k, v in d.items()}


def _normalise(kind: str, x: int, y: int, w: int, h: int, fw: int, fh: int) -> Target:
    cx, cy = x + w / 2, y + h / 2
    return Target(kind, (cx / fw) * 2 - 1, (cy / fh) * 2 - 1, w / fw, (x, y, w, h))


class Vision:
    """Runs at most one detector per frame on a down-scaled copy."""

    WORK_WIDTH = 320

    def __init__(self) -> None:
        self.face_cascade = cv2.CascadeClassifier()
        for path in FACE_MODEL_PATHS:
            if os.path.isfile(path) and self.face_cascade.load(path):
                break
        else:
            log.warning("face model not found (looked in %s); face follow disabled", FACE_MODEL_PATHS)
        self.kernel = np.ones((5, 5), np.uint8)

    def detect(self, frame: np.ndarray, mode: str | None, color: str = "red") -> Target | None:
        if mode is None:
            return None
        fh, fw = frame.shape[:2]
        scale = self.WORK_WIDTH / fw
        small = cv2.resize(frame, (self.WORK_WIDTH, int(fh * scale)))
        if mode == "face":
            if self.face_cascade.empty():
                return None
            hit = self._face(small)
        elif mode == "color":
            hit = self._color(small, color)
        else:
            return None
        if hit is None:
            return None
        x, y, w, h = (int(v / scale) for v in hit)
        return _normalise(mode, x, y, w, h, fw, fh)

    def _face(self, img: np.ndarray):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(24, 24))
        if len(faces) == 0:
            return None
        return max(faces, key=lambda f: f[2] * f[3])

    def _color(self, img: np.ndarray, color: str):
        ranges = COLOR_RANGES.get(color)
        if not ranges:
            return None
        hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
        mask = None
        for lo, hi in ranges:
            part = cv2.inRange(hsv, np.array(lo), np.array(hi))
            mask = part if mask is None else cv2.bitwise_or(mask, part)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        biggest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(biggest) < 150:  # ignore specks (~0.2% of 320x240)
            return None
        return cv2.boundingRect(biggest)


def draw_overlay(frame: np.ndarray, target: Target | None) -> None:
    """Draw crosshair and detection box in-place."""
    h, w = frame.shape[:2]
    cv2.line(frame, (w // 2 - 10, h // 2), (w // 2 + 10, h // 2), (255, 255, 255), 1)
    cv2.line(frame, (w // 2, h // 2 - 10), (w // 2, h // 2 + 10), (255, 255, 255), 1)
    if target is not None:
        x, y, bw, bh = target.box
        col = BOX_COLORS.get(target.kind, (255, 255, 255))
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), col, 2)
        cv2.putText(frame, target.kind, (x, max(12, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
