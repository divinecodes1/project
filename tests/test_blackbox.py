"""Black-box analyzer: each failure type, from synthetic logs."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("blackbox", ROOT / "tools" / "blackbox.py")
bb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bb)


def sample(t, boot="aaaa", **kw):
    base = {"t": float(t), "boot": boot, "kind": "s", "temp_c": 70.0, "pi_5v": 5.1, "throttle_flags": [],
            "app_ok": True, "loop_hz": 20.0, "batt_v": 7.8, "svc": "active/running", "svc_pid": 100,
            "svc_restarts": 0, "wifi_dbm": -55.0, "speed": 30}
    base.update(kw)
    return base


def drive(n, t0=0, **kw):
    return [sample(t0 + i, **kw) for i in range(n)]


def test_brownout_reboot():
    recs = drive(120)
    recs += [sample(120 + i, pi_5v=4.62, batt_v=6.9, throttle_flags=["UNDERVOLTAGE_NOW", "undervoltage_since_boot"])
             for i in range(5)]
    recs += drive(30, t0=200, boot="bbbb", speed=0)                       # after the reset
    res = bb.analyze(recs)
    assert res["failure"] == "reboot" and "BROWNOUT" in res["verdict"]
    assert any("min 4.62 V" in e for e in res["evidence"])


def test_crash_and_restart_shows_traceback():
    recs = drive(60)
    recs.append({"t": 60.2, "boot": "aaaa", "kind": "app", "line": "picar-os: Traceback (most recent call last):"})
    recs += [sample(61 + i, app_ok=False, svc="activating/auto-restart", svc_pid=None, svc_restarts=1)
             for i in range(3)]
    res = bb.analyze(recs)
    assert res["failure"] == "app_down" or res["failure"] == "app_restart"
    assert "Traceback" in " ".join(res["evidence"])


def test_hang_process_alive_but_silent():
    recs = drive(60)
    recs += [sample(60 + i, app_ok=False, loop_hz=None) for i in range(10)]   # same PID, still active
    recs.append({"t": 61.0, "boot": "aaaa", "kind": "kernel", "line": "i2c i2c-1: controller timed out"})
    res = bb.analyze(recs)
    assert res["failure"] == "app_down" and "HUNG" in res["verdict"]
    assert any("i2c" in e for e in res["evidence"])


def test_heat_before_reset_is_reported():
    recs = drive(60, temp_c=86.5, throttle_flags=["TEMP_LIMIT_NOW", "throttled_since_boot"])
    recs += drive(10, t0=120, boot="cccc")
    res = bb.analyze(recs)
    assert res["failure"] == "reboot" and "thermal" in res["verdict"].lower()


def test_no_failure_and_weak_wifi_hint():
    res = bb.analyze(drive(30, wifi_dbm=-82.0))
    assert res["failure"] == "none" and "Wi-Fi signal was weak" in res["verdict"]


def test_torn_last_line_after_power_cut(tmp_path):
    f = tmp_path / "x.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in drive(10)) + '\n{"t": 10.0, "boot": "aa', encoding="utf-8")
    assert len(bb.load([f])) == 10


def test_probes_never_raise_off_the_pi():
    """On a machine without vcgencmd, /proc or a running PiCar OS every probe returns quietly."""
    assert isinstance(bb.pi_health(), dict)
    assert isinstance(bb.wifi(), dict)
    assert isinstance(bb.service(), dict)
    assert bb.app_state(port=1)["app_ok"] is False
