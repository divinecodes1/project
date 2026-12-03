"""Motor fail-safe: the wheels must stop when PiCar OS stops working.

The Robot HAT's microcontroller generates the motor PWM by itself and keeps repeating the last
command. So if the control loop freezes (a stuck I2C bus, a deadlock), the process crashes, or
the Pi resets, the car drives on with nobody in control - the "app lost connection and the motor
kept turning" failure. Three layers stop it:

  1. LoopWatchdog (this process): the 20 Hz control loop beats it every tick. If the beats stop
     while the car moves (1.5 s) or for long at all (8 s), it resets the HAT's microcontroller
     through its reset GPIO - not I2C, which may be the thing that is stuck - and exits, so
     systemd restarts PiCar OS cleanly (the MCU must be re-initialised after a reset anyway).
  2. systemd: the loop's beats are forwarded as WATCHDOG=1. If the whole process freezes (the
     watchdog thread can't run either) systemd kills it after WatchdogSec=10; ExecStopPost=tools/motor_stop.py resets
     the MCU after every exit - crash, kill or normal stop - before the restart.
  3. Boot: picar-motor-stop.service resets the MCU early at boot, ending a run-away that started
     when the Pi browned out and rebooted.
"""
from __future__ import annotations

import logging
import os
import socket
import threading
import time
from pathlib import Path
from typing import Callable

log = logging.getLogger("picar.failsafe")

STALL_MOVING_S = 1.5        # no control-loop tick for this long while the motors run -> stop
STALL_ANY_S = 8.0           # ...or this long at all (before systemd's WatchdogSec=10 kills us)
CHECK_S = 0.1
NOTIFY_EVERY_S = 0.5        # forward beats to systemd at most this often
EXIT_CODE = 70              # EX_SOFTWARE: systemd's Restart=on-failure restarts us


def sd_notify(message: str) -> bool:
    """Send a systemd notification (READY=1, WATCHDOG=1, STATUS=...). No-op outside systemd."""
    addr = os.environ.get("NOTIFY_SOCKET")
    if not addr or not hasattr(socket, "AF_UNIX"):
        return False
    if addr.startswith("@"):
        addr = "\0" + addr[1:]                    # abstract namespace socket
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
            # called from the 20 Hz control loop: a full socket buffer must never block it
            s.setblocking(False)
            s.connect(addr)
            s.sendall(message.encode())
        return True
    except OSError as exc:
        log.debug("sd_notify failed: %s", exc)
        return False


def reset_motor_controller() -> bool:
    """Reset the Robot HAT microcontroller: its PWM outputs stop, so the motors stop.

    Uses the MCU reset GPIO through robot_hat, which works even when the I2C bus is stuck.
    Afterwards the HAT needs re-initialising (a new Picarx()), i.e. a PiCar OS restart.
    """
    try:
        try:
            from robot_hat import reset_mcu
        except ImportError:
            from robot_hat.utils import reset_mcu
        reset_mcu()
        return True
    except Exception as exc:  # noqa: BLE001 - no HAT, GPIO busy, library missing
        log.error("could not reset the motor controller: %s", exc)
        return False


class LoopWatchdog:
    """Watches the control loop; stops the motors and exits if it stalls."""

    def __init__(self, moving_fn: Callable[[], bool], stall_moving_s: float = STALL_MOVING_S,
                 stall_any_s: float = STALL_ANY_S, on_stall: Callable[[str], None] | None = None,
                 clock: Callable[[], float] = time.monotonic, log_path: Path | None = None) -> None:
        self.moving_fn = moving_fn
        self.stall_moving_s, self.stall_any_s = stall_moving_s, stall_any_s
        self.on_stall = on_stall or self._stop_and_exit
        self.clock = clock
        self.log_path = log_path
        self.armed = False                         # production only: never kill a test runner
        self.notify = False                        # forward beats to systemd (Type=notify + WatchdogSec)
        self.tripped: str | None = None
        self._last_beat: float | None = None
        self._last_notify = 0.0
        self._running = False
        self._thread: threading.Thread | None = None

    def ready(self, arm: bool = True) -> None:
        """PiCar OS is up: tell systemd (starts its watchdog) and, on the real car, arm the
        in-process stall action. PICAR_WATCHDOG=0 disarms the in-process action only."""
        self.notify = sd_notify("READY=1")
        if arm and os.environ.get("PICAR_WATCHDOG", "1") == "0":
            log.warning("control-loop stall watchdog disabled by PICAR_WATCHDOG=0")
        elif arm:
            self.armed = True
            if self._last_beat is None:
                # start the clock now: a control loop that hangs in its very first tick
                # (stuck I2C at start-up) never beats, and would otherwise never trip
                self._last_beat = self.clock()

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._run, name="loop-watchdog", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        self.armed = False                         # a deliberate shutdown (loop stopped) is not a stall
        sd_notify("STOPPING=1")

    def beat(self) -> None:
        """Called by the control loop after every tick."""
        now = self.clock()
        self._last_beat = now
        if self.notify and now - self._last_notify >= NOTIFY_EVERY_S:
            self._last_notify = now
            sd_notify("WATCHDOG=1")

    def check(self) -> str | None:
        """One watchdog check. Returns the stall reason if it fired."""
        if not self.armed or self._last_beat is None or self.tripped:
            return None
        silent = self.clock() - self._last_beat
        try:
            moving = bool(self.moving_fn())
        except Exception:  # noqa: BLE001
            moving = True                          # unknown: assume the worst
        if (moving and silent >= self.stall_moving_s) or silent >= self.stall_any_s:
            self.tripped = (f"control loop silent for {silent:.1f} s"
                            + (" while the motors were running" if moving else ""))
            self.on_stall(self.tripped)
            return self.tripped
        return None

    def _run(self) -> None:
        while self._running:
            self.check()
            time.sleep(CHECK_S)

    def _stop_and_exit(self, reason: str) -> None:
        # Stop the wheels before anything that takes a lock: the stalled thread may hold the
        # logging handler lock (e.g. blocked writing to a full stdout pipe), and logging first
        # - or logging.shutdown(), which takes every handler lock - would hang right here.
        ok = reset_motor_controller()
        self._record(reason, ok)
        sd_notify(f"STATUS=fail-safe: {reason}")
        log.critical("FAIL-SAFE: %s - motor controller reset %s, restarting PiCar OS",
                     reason, "ok" if ok else "FAILED")
        os._exit(EXIT_CODE)                        # no clean-up: the stuck thread may hold every lock

    def _record(self, reason: str, motor_reset: bool) -> None:
        if not self.log_path:
            return
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {reason}; motor controller reset: "
                        f"{'ok' if motor_reset else 'FAILED'}\n")
                f.flush()
                os.fsync(f.fileno())
        except OSError:
            pass
