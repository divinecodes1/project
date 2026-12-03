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


def _num(text: str | None, conv=float):
    """First whitespace-separated field of `text` as a number, or None if missing/garbled."""
    try:
        return conv(text.split()[0]) if text else None
    except (ValueError, IndexError):
        return None


def info() -> dict:
    temp = _num(_read("/sys/class/thermal/thermal_zone0/temp"), int)
    uptime = _num(_read("/proc/uptime"))
    load = _num(_read("/proc/loadavg"))
    mem = {}
    for line in (_read("/proc/meminfo") or "").splitlines():
        k, _, v = line.partition(":")
        if k in ("MemTotal", "MemAvailable"):
            kb = _num(v, int)
            if kb is not None:
                mem[k] = kb // 1024
    throttled = None
    if shutil.which("vcgencmd"):
        try:
            out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True,
                                 text=True, timeout=2).stdout
            throttled = int(out.strip().split("=")[1], 16)
        except Exception:  # noqa: BLE001
            pass
    try:
        disk_free = round(shutil.disk_usage("/").free / 1e9, 1)
    except OSError:
        disk_free = None
    return {
        "hostname": socket.gethostname(),
        "ips": ip_addresses(),
        "cpu_temp": round(temp / 1000, 1) if temp is not None else None,
        "uptime_s": int(uptime) if uptime is not None else None,
        "load": load,
        "mem_total_mb": mem.get("MemTotal"),
        "mem_avail_mb": mem.get("MemAvailable"),
        "disk_free_gb": disk_free,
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


_photo_lock = threading.Lock()


def save_photo(jpeg: bytes) -> str:
    """Save a JPEG under a new name (two photos in the same second no longer overwrite each
    other); written to a temp file and renamed, so a power cut never leaves a half photo."""
    with _photo_lock:
        PHOTO_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        name, n = stamp + ".jpg", 1
        while (PHOTO_DIR / name).exists():
            n += 1
            name = f"{stamp}-{n}.jpg"
        tmp = PHOTO_DIR / (name + ".part")
        try:
            tmp.write_bytes(jpeg)
            tmp.replace(PHOTO_DIR / name)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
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
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if res.returncode != 0:
                log.error("%s failed (exit %d): %s", action, res.returncode,
                          (res.stderr or "").strip()[:200] or "is passwordless sudo allowed for systemctl?")
        except Exception as exc:  # noqa: BLE001 - no sudo/systemctl (dev machine), timeout
            log.error("%s failed: %s", action, exc)

    threading.Thread(target=later, daemon=True).start()
