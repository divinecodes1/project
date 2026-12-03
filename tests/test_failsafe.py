"""Motor fail-safe: stall watchdog, systemd notify, motor-controller reset."""
import socket
import sys
import tempfile
import types

import pytest

from picar_os import failsafe
from picar_os.failsafe import LoopWatchdog, reset_motor_controller, sd_notify


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def make(moving=True):
    clock, fired = Clock(), []
    state = {"moving": moving}
    dog = LoopWatchdog(lambda: state["moving"], on_stall=fired.append, clock=clock)
    dog.armed = True
    return dog, clock, fired, state


def test_moving_stall_trips_after_threshold():
    dog, clock, fired, _ = make(moving=True)
    dog.beat()
    clock.t += 1.4
    assert dog.check() is None
    clock.t += 0.2
    assert "motors were running" in dog.check()
    assert len(fired) == 1
    clock.t += 5
    dog.check()
    assert len(fired) == 1                           # fires once


def test_parked_car_tolerates_longer_pause_but_not_forever():
    dog, clock, fired, _ = make(moving=False)
    dog.beat()
    clock.t += 5
    assert dog.check() is None
    clock.t += failsafe.STALL_ANY_S
    assert dog.check() and fired


def test_regular_beats_never_trip():
    dog, clock, fired, _ = make(moving=True)
    for _ in range(200):
        dog.beat()
        clock.t += 0.05
        assert dog.check() is None
    assert not fired


def test_unarmed_or_never_beaten_never_trips():
    dog, clock, fired, _ = make()
    clock.t += 100
    assert dog.check() is None                       # loop has not started yet
    dog.armed = False
    dog.beat()
    clock.t += 100
    assert dog.check() is None and not fired


def test_moving_fn_error_counts_as_moving():
    clock, fired = Clock(), []
    dog = LoopWatchdog(lambda: 1 / 0, on_stall=fired.append, clock=clock)
    dog.armed = True
    dog.beat()
    clock.t += failsafe.STALL_MOVING_S
    assert dog.check() and fired


def test_disable_env_keeps_stall_action_off(monkeypatch):
    monkeypatch.setenv("PICAR_WATCHDOG", "0")
    monkeypatch.delenv("NOTIFY_SOCKET", raising=False)
    dog = LoopWatchdog(lambda: True)
    dog.ready(arm=True)
    assert not dog.armed and not dog.notify


def test_stall_action_resets_mcu_logs_and_exits(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(failsafe, "reset_motor_controller", lambda: calls.append("reset") or True)
    monkeypatch.setattr(failsafe.os, "_exit", lambda code: calls.append(code))
    dog = LoopWatchdog(lambda: True, log_path=tmp_path / "failsafe.log")
    dog._stop_and_exit("control loop silent for 2.0 s")
    assert calls == ["reset", failsafe.EXIT_CODE]
    assert "motor controller reset: ok" in (tmp_path / "failsafe.log").read_text()


def test_reset_uses_robot_hat(monkeypatch):
    called = []
    fake = types.ModuleType("robot_hat")
    fake.reset_mcu = lambda: called.append(1)
    monkeypatch.setitem(sys.modules, "robot_hat", fake)
    assert reset_motor_controller() is True and called == [1]


def test_reset_without_robot_hat_returns_false(monkeypatch):
    monkeypatch.setitem(sys.modules, "robot_hat", None)        # import raises ImportError
    monkeypatch.setitem(sys.modules, "robot_hat.utils", None)
    assert reset_motor_controller() is False


def test_sd_notify_without_systemd_is_noop(monkeypatch):
    monkeypatch.delenv("NOTIFY_SOCKET", raising=False)
    assert sd_notify("WATCHDOG=1") is False


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX") or sys.platform == "win32", reason="needs unix datagram sockets")
def test_sd_notify_sends_datagram_and_beats_are_rate_limited(monkeypatch):
    import os
    path = os.path.join(tempfile.mkdtemp(), "notify.sock")
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    srv.bind(path)
    srv.settimeout(1)
    monkeypatch.setenv("NOTIFY_SOCKET", path)
    clock = Clock()
    dog = LoopWatchdog(lambda: False, clock=clock)
    dog.ready(arm=False)
    assert dog.notify and srv.recv(64) == b"READY=1"
    dog.beat()
    clock.t += 0.1
    dog.beat()                                       # within NOTIFY_EVERY_S: not sent
    clock.t += 0.5
    dog.beat()
    srv.settimeout(0.2)
    got = []
    try:
        while True:
            got.append(srv.recv(64))
    except socket.timeout:
        pass
    assert got == [b"WATCHDOG=1", b"WATCHDOG=1"]
    srv.close()


def test_hardware_moving_flag():
    sys.modules.setdefault("pwd", types.ModuleType("pwd"))  # hardware.py imports pwd (Linux only)
    from picar_os.hardware import Hardware
    hw = Hardware.__new__(Hardware)
    hw._speed, hw._cmd_speed = 0, 0.0
    assert not hw.moving
    hw._cmd_speed = 30                               # I2C write started but never returned
    assert hw.moving
