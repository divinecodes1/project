"""Raspberry Pi system helpers: health info, speech, photos, power."""
from __future__ import annotations

import logging
import shutil
import socket
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

log = logging.getLogger(__name__)

PHOTO_DIR = Path.home() / "Pictures" / "picar-os"
_speak_lock = threading.Lock()


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def ip_addresses() -> list[str]:
    try:
        out = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=2).stdout
        return [ip for ip in out.split() if ":" not in ip]
    except Exception:  # noqa: BLE001
        return []


def info() -> dict:
    temp = _read("/sys/class/thermal/thermal_zone0/temp")
    uptime = _read("/proc/uptime")
    load = _read("/proc/loadavg")
    mem = {}
    for line in (_read("/proc/meminfo") or "").splitlines():
        k, _, v = line.partition(":")
        if k in ("MemTotal", "MemAvailable"):
            mem[k] = int(v.split()[0]) // 1024
    throttled = None
    if shutil.which("vcgencmd"):
        try:
            out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True,
                                 text=True, timeout=2).stdout
            throttled = int(out.strip().split("=")[1], 16)
        except Exception:  # noqa: BLE001
            pass
    disk = shutil.disk_usage("/")
    return {
        "hostname": socket.gethostname(),
        "ips": ip_addresses(),
        "cpu_temp": round(int(temp) / 1000, 1) if temp else None,
        "uptime_s": int(float(uptime.split()[0])) if uptime else None,
        "load": float(load.split()[0]) if load else None,
        "mem_total_mb": mem.get("MemTotal"),
        "mem_avail_mb": mem.get("MemAvailable"),
        "disk_free_gb": round(disk.free / 1e9, 1),
        "undervoltage_now": bool(throttled & 0x1) if throttled is not None else None,
        "throttled_now": bool(throttled & 0x4) if throttled is not None else None,
    }


def speak(text: str, enable_speaker=None) -> bool:
    """Say text through the Robot HAT speaker (espeak). Non-blocking."""
    text = " ".join(text.split())[:200]
    if not text or not shutil.which("espeak"):
        return False

    def run() -> None:
        with _speak_lock:
            if enable_speaker:
                enable_speaker()
            try:
                wav = subprocess.run(["espeak", "-s", "150", "-a", "180", "--stdout", "--", text],
                                     capture_output=True, timeout=20).stdout
                subprocess.run(["aplay", "-q"], input=wav, timeout=30)
            except Exception as exc:  # noqa: BLE001
                log.warning("speak failed: %s", exc)

    threading.Thread(target=run, daemon=True).start()
    return True


def save_photo(jpeg: bytes) -> str:
    PHOTO_DIR.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime("%Y%m%d-%H%M%S") + ".jpg"
    (PHOTO_DIR / name).write_bytes(jpeg)
    return name


def list_photos(limit: int = 30) -> list[str]:
    if not PHOTO_DIR.is_dir():
        return []
    files = sorted(PHOTO_DIR.glob("*.jpg"), reverse=True)
    return [f.name for f in files[:limit]]


def power(action: str) -> None:
    """Reboot or shut down the Pi a moment after the HTTP response is sent."""
    cmd = {"reboot": ["sudo", "-n", "systemctl", "reboot"],
           "shutdown": ["sudo", "-n", "systemctl", "poweroff"]}[action]

    def later() -> None:
        time.sleep(1.5)
        subprocess.run(cmd)

    threading.Thread(target=later, daemon=True).start()
