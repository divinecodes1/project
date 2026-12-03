#!/usr/bin/env python3
"""Black-box recorder for "the car dies after a few minutes" problems (Raspberry Pi 5 + PiCar-X).

Symptom it was written for: after 2-5 minutes of driving the app loses the connection and the
wheels keep turning. The Robot HAT's microcontroller keeps generating the last motor PWM on its
own, so ANY failure of the Pi side looks the same from the outside:

  brownout     battery sags under motor load, the Pi 5 resets (Wi-Fi gone, HAT keeps driving)
  overheating  the fan-less Pi passes 85 C and throttles hard
  crash        PiCar OS dies (systemd restarts it after 3 s)
  hang         PiCar OS stops responding (e.g. a stuck I2C bus), the control loop freezes
  wifi         the car is fine but the phone can't reach it

This process runs separately from PiCar OS and writes one line per second to disk with fsync,
so the last seconds before a failure survive a hang, a crash and even a power loss / reboot.
`analyze` then reads the end of the log(s) and says which of the above it was.

    python3 tools/blackbox.py record            # leave running (or install the service, see below)
    python3 tools/blackbox.py analyze           # after the failure (after a reboot, too)

Run it as a service so it starts at boot and survives everything:
    sudo cp tools/picar-blackbox.service /etc/systemd/system/ && sudo systemctl enable --now picar-blackbox
Also make the system journal persistent, so kernel messages from before a reboot are kept:
    sudo mkdir -p /var/log/journal && sudo systemctl restart systemd-journald
Standard library only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "blackbox"
STATE_URL = "http://127.0.0.1:{port}/api/state"
KERNEL_PAT = re.compile(r"under-?voltage|voltage|brcmfmac|wlan0|i2c|oom|out of memory|throttl|thermal|"
                        r"reset|watchdog|hung task|blocked for more than|segfault|killed process", re.I)
APP_PAT = re.compile(r"ERROR|CRITICAL|Traceback|Exception|Error:|WARNING|Hardware error|killed|Main process exited", re.I)
THROTTLE_BITS = {0: "UNDERVOLTAGE_NOW", 1: "FREQ_CAPPED_NOW", 2: "THROTTLED_NOW", 3: "TEMP_LIMIT_NOW",
                 16: "undervoltage_since_boot", 17: "freq_capped_since_boot", 18: "throttled_since_boot",
                 19: "temp_limit_since_boot"}


# ------------------------------------------------------------------ probes (each must be fast and never raise)
def run(cmd: list[str], timeout: float = 1.0) -> str:
    if not shutil.which(cmd[0]):
        return ""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def read(path: str) -> str:
    try:
        return Path(path).read_text(encoding="ascii", errors="replace")
    except OSError:
        return ""


def boot_id() -> str:
    return read("/proc/sys/kernel/random/boot_id").strip()[:8] or "noboot"


def pi_health() -> dict:
    out: dict = {}
    t = read("/sys/class/thermal/thermal_zone0/temp").strip()
    out["temp_c"] = round(int(t) / 1000, 1) if t.isdigit() else None
    m = re.search(r"0x([0-9a-fA-F]+)", run(["vcgencmd", "get_throttled"]))
    if m:
        bits = int(m.group(1), 16)
        out["throttled"] = hex(bits)
        out["throttle_flags"] = [name for b, name in THROTTLE_BITS.items() if bits >> b & 1]
    m = re.search(r"EXT5V_V volt\(\d+\)=([\d.]+)V", run(["vcgencmd", "pmic_read_adc", "EXT5V_V"]))
    out["pi_5v"] = round(float(m.group(1)), 3) if m else None          # Pi 5 input rail: <4.8 V is trouble
    m = re.search(r"=(\d+)", run(["vcgencmd", "measure_clock", "arm"]))
    out["arm_mhz"] = round(int(m.group(1)) / 1e6) if m else None
    la = read("/proc/loadavg").split()
    out["load1"] = float(la[0]) if la else None
    mem = dict(re.findall(r"(\w+):\s+(\d+)", read("/proc/meminfo")))
    out["mem_avail_mb"] = int(mem["MemAvailable"]) // 1024 if "MemAvailable" in mem else None
    up = read("/proc/uptime").split()
    out["uptime_s"] = round(float(up[0])) if up else None
    return out


def wifi() -> dict:
    out: dict = {}
    for line in read("/proc/net/wireless").splitlines()[2:]:
        f = line.split()
        if f and f[0].startswith("wlan"):
            out["wifi_link"] = float(f[2].rstrip("."))
            out["wifi_dbm"] = float(f[3].rstrip("."))
    link = run(["iw", "dev", "wlan0", "link"])
    out["wifi_connected"] = "Connected to" in link if link else None
    m = re.search(r"tx bitrate:\s*([\d.]+)", link)
    out["wifi_mbps"] = float(m.group(1)) if m else None
    return out


def gateway_ip() -> str | None:
    for line in read("/proc/net/route").splitlines()[1:]:
        f = line.split()
        if len(f) > 2 and f[1] == "00000000":
            h = f[2]
            return ".".join(str(int(h[i:i + 2], 16)) for i in (6, 4, 2, 0))
    return None


def ping(ip: str | None) -> float | None:
    if not ip:
        return None
    m = re.search(r"time=([\d.]+)", run(["ping", "-c", "1", "-W", "1", ip], timeout=1.5))
    return float(m.group(1)) if m else None


def service() -> dict:
    txt = run(["systemctl", "show", "picar-os", "-p", "ActiveState,SubState,MainPID,NRestarts"])
    d = dict(line.split("=", 1) for line in txt.splitlines() if "=" in line)
    return {"svc": f"{d.get('ActiveState', '?')}/{d.get('SubState', '?')}" if d else None,
            "svc_pid": int(d["MainPID"]) if d.get("MainPID", "").isdigit() else None,
            "svc_restarts": int(d["NRestarts"]) if d.get("NRestarts", "").isdigit() else None}


def app_state(port: int) -> dict:
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(STATE_URL.format(port=port), timeout=1.5) as r:
            st = json.loads(r.read().decode("utf-8", "replace"))
    except Exception as exc:  # noqa: BLE001
        return {"app_ok": False, "app_err": type(exc).__name__}
    tel = st.get("telemetry", st) if isinstance(st, dict) else {}
    power = tel.get("power") or {}
    return {"app_ok": True, "app_ms": round((time.monotonic() - t0) * 1000),
            "loop_hz": tel.get("loop_hz"), "mode": tel.get("mode"), "speed": tel.get("speed"),
            "steer": tel.get("steer"), "estop": tel.get("estop"), "batt_v": tel.get("battery"),
            "batt_measured": power.get("measured"), "batt_soc": tel.get("battery_soc"),
            "charging": power.get("charging"), "sonar_ok": tel.get("sonar_ok"), "speaking": st.get("speaking"),
            "intervention": (tel.get("intervention") or {}).get("reason")}


# ------------------------------------------------------------------ recorder
class Recorder:
    def __init__(self, out_dir: Path, port: int, quiet: bool) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.boot = boot_id()
        self.path = out_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-boot{self.boot}.jsonl"
        self.f = open(self.path, "a", encoding="utf-8")
        self.port, self.quiet = port, quiet
        self.lock = threading.Lock()
        self.gw = gateway_ip()

    def write(self, rec: dict) -> None:
        line = json.dumps(rec, separators=(",", ":"))
        with self.lock:
            self.f.write(line + "\n")
            self.f.flush()
            os.fsync(self.f.fileno())          # survives a power cut / reset right after this line

    def follow(self, kind: str, cmd: list[str], pattern: re.Pattern) -> None:
        """Copy interesting lines from a journal stream (kernel or PiCar OS) into the log."""
        if not shutil.which(cmd[0]):
            return
        try:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError:
            return
        for line in p.stdout:
            if pattern.search(line):
                self.write({"t": round(time.time(), 2), "boot": self.boot, "kind": kind, "line": line.strip()[:400]})

    def loop(self) -> None:
        threading.Thread(target=self.follow, args=("kernel", ["journalctl", "-k", "-f", "-n", "0", "-o", "short-iso"],
                                                   KERNEL_PAT), daemon=True).start()
        threading.Thread(target=self.follow, args=("app", ["journalctl", "-u", "picar-os", "-f", "-n", "0",
                                                           "-o", "short-iso"], APP_PAT), daemon=True).start()
        self.write({"t": round(time.time(), 2), "boot": self.boot, "kind": "start", "file": self.path.name})
        n = 0
        while True:
            t0 = time.monotonic()
            rec = {"t": round(time.time(), 2), "boot": self.boot, "kind": "s"}
            rec.update(pi_health())
            rec.update(service())
            rec.update(app_state(self.port))
            if n % 3 == 0:
                rec.update(wifi())
                rec["gw_ms"] = ping(self.gw)
            self.write(rec)
            if not self.quiet and n % 5 == 0:
                print(fmt(rec), flush=True)
            n += 1
            time.sleep(max(0.0, 1.0 - (time.monotonic() - t0)))


def fmt(r: dict) -> str:
    return (f"{time.strftime('%H:%M:%S', time.localtime(r['t']))}  temp {r.get('temp_c')}C  "
            f"5V {r.get('pi_5v')}  batt {r.get('batt_measured') or r.get('batt_v')}V  "
            f"flags {','.join(r.get('throttle_flags') or []) or '-'}  app {'ok' if r.get('app_ok') else 'DOWN'} "
            f"{r.get('loop_hz')}Hz  speed {r.get('speed')}  wifi {r.get('wifi_dbm')}dBm gw {r.get('gw_ms')}ms  "
            f"svc {r.get('svc')} restarts {r.get('svc_restarts')}")


# ------------------------------------------------------------------ analyzer
def load(files: list[Path]) -> list[dict]:
    recs = []
    for f in files:
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                recs.append(json.loads(line))
            except ValueError:
                continue                        # a torn last line from a power cut
    return sorted(recs, key=lambda r: r.get("t", 0))


def analyze(recs: list[dict], window_s: float = 60.0) -> dict:
    """Find the failure and classify it from what the last seconds before it looked like."""
    samples = [r for r in recs if r.get("kind") == "s"]
    if len(samples) < 5:
        return {"verdict": "not enough data", "evidence": ["record at least a few seconds first"]}
    failure, kind = None, None
    for prev, cur in zip(samples, samples[1:]):
        if cur["boot"] != prev["boot"]:
            failure, kind = prev, "reboot"
            break
        if cur["t"] - prev["t"] > 10:
            failure, kind = prev, "gap"
            break
        if prev.get("app_ok") and not cur.get("app_ok"):
            failure, kind = prev, "app_down"
            break
        if (cur.get("svc_restarts") or 0) > (prev.get("svc_restarts") or 0):
            failure, kind = prev, "app_restart"
            break
    last = samples[-1]
    if failure is None:
        failure, kind = last, "none"
    t_fail = failure["t"]
    before = [r for r in samples if t_fail - window_s <= r["t"] <= t_fail]
    lines = [r for r in recs if r.get("kind") in ("kernel", "app") and t_fail - window_s <= r["t"] <= t_fail + 15]

    def vals(key):
        return [r[key] for r in before if isinstance(r.get(key), (int, float))]

    temps, five, batt = vals("temp_c"), vals("pi_5v"), vals("batt_measured") or vals("batt_v")
    flags = set(f for r in before for f in (r.get("throttle_flags") or []))
    hz = vals("loop_hz")
    dbm = vals("wifi_dbm")
    ev: list[str] = []
    verdicts: list[str] = []

    if temps:
        ev.append(f"CPU temperature in the last {window_s:.0f} s: max {max(temps)} C (last {temps[-1]} C)")
    if five:
        ev.append(f"Pi 5 V input rail: min {min(five)} V (last {five[-1]} V)")
    if batt:
        ev.append(f"Battery: min {min(batt)} V, max {max(batt)} V (last {batt[-1]} V)")
    if flags:
        ev.append("Firmware flags: " + ", ".join(sorted(flags)))
    if hz:
        ev.append(f"Control loop: min {min(hz)} Hz (normal ~20)")
    if dbm:
        ev.append(f"Wi-Fi signal: min {min(dbm)} dBm (last {dbm[-1]} dBm)")
    ev += [f"{r['kind']} log: {r['line']}" for r in lines[-12:]]

    undervolt = any("UNDERVOLTAGE" in f.upper() for f in flags) or (five and min(five) < 4.75) or \
        any(re.search(r"under-?voltage", r["line"], re.I) for r in lines)
    hot = (temps and max(temps) >= 85) or any("TEMP_LIMIT" in f.upper() or "THROTTLED" in f.upper() for f in flags)

    if kind == "none":
        verdicts.append("No failure in this log yet. Leave the recorder running and reproduce the problem.")
    elif kind in ("reboot", "gap"):
        verdicts.append("The Raspberry Pi itself stopped (log gap" + (" and a new boot" if kind == "reboot" else "")
                        + ") - power loss or reset, not a software crash.")
        if undervolt:
            verdicts.append("BROWNOUT: undervoltage before the reset. The battery/HAT 5 V supply sagged under load "
                            "(low or weak cells, motors starting, fan-less Pi at full CPU). Charge or replace the "
                            "18650 cells, check the battery connector, and lower max speed / acceleration.")
        elif batt and min(batt) < 6.8:
            verdicts.append("Battery was very low before the reset (< 6.8 V under load): likely brownout.")
        elif hot:
            verdicts.append("The Pi was at its thermal limit before the reset: fit the active cooler.")
        else:
            verdicts.append("No undervoltage or heat recorded before it - check the battery wiring/switch and the "
                            "HAT connection for an intermittent contact (vibration while driving).")
    elif kind == "app_restart":
        verdicts.append("PiCar OS CRASHED and systemd restarted it. The motors ran on while it was down. "
                        "See the app log lines below for the error.")
    elif kind == "app_down":
        svc_after = next((r for r in samples if r["t"] > t_fail), {})
        if svc_after.get("svc", "").startswith("active") and svc_after.get("svc_pid") == failure.get("svc_pid"):
            verdicts.append("PiCar OS HUNG: the process is still running but stopped answering (a stuck I2C bus or "
                            "a deadlock). Check the kernel log for i2c errors below.")
        else:
            verdicts.append("PiCar OS stopped (process exited). See the app log lines below.")
    if kind != "none" and hot and not any("thermal" in v.lower() for v in verdicts):
        verdicts.append("Also: the Pi was at its thermal limit (>= 85 C / throttled). Fit the active cooler.")
    if kind in ("none", "app_down") and dbm and min(dbm) < -75:
        verdicts.append("Wi-Fi signal was weak (< -75 dBm): the phone may lose the car even when it runs fine.")
    return {"failure": kind, "at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_fail)),
            "verdict": " ".join(verdicts), "evidence": ev,
            "last_seconds": [fmt(r) for r in before[-8:]]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="log once per second until stopped")
    r.add_argument("--out", type=Path, default=OUT_DIR)
    r.add_argument("--port", type=int, default=int(os.environ.get("PICAR_OS_PORT", 8080)))
    r.add_argument("--quiet", action="store_true")
    a = sub.add_parser("analyze", help="classify the last failure")
    a.add_argument("--dir", type=Path, default=OUT_DIR)
    a.add_argument("--files", type=int, default=3, help="how many of the newest logs to read (spans reboots)")
    a.add_argument("--window", type=float, default=60.0, help="seconds before the failure to examine")
    args = ap.parse_args()
    if args.cmd == "record":
        rec = Recorder(args.out, args.port, args.quiet)
        print(f"recording to {rec.path} (Ctrl+C to stop)", flush=True)
        try:
            rec.loop()
        except KeyboardInterrupt:
            pass
    else:
        files = sorted(args.dir.glob("*.jsonl"))[-args.files:]
        if not files:
            sys.exit(f"no logs in {args.dir} - run 'record' first")
        res = analyze(load(files), args.window)
        print(f"Failure: {res.get('failure')} at {res.get('at')}\n")
        print("VERDICT: " + res["verdict"] + "\n")
        print("Evidence:")
        for e in res["evidence"]:
            print("  - " + e)
        if res.get("last_seconds"):
            print("\nLast seconds before the failure:")
            for line in res["last_seconds"]:
                print("  " + line)


if __name__ == "__main__":
    main()
