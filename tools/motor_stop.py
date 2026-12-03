#!/usr/bin/env python3
"""Stop the PiCar-X motors from outside PiCar OS by resetting the Robot HAT microcontroller.

Run by systemd after PiCar OS exits for any reason (ExecStopPost in picar-os.service) and early
at boot (picar-motor-stop.service), so a crash, a kill or a brownout reboot never leaves the
wheels turning. Also handy by hand:  python3 tools/motor_stop.py
Exit code 0 = reset done, 1 = could not reset (no HAT / library missing) - never blocks long.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from picar_os.failsafe import reset_motor_controller  # noqa: E402

if __name__ == "__main__":
    ok = reset_motor_controller()
    print("motor controller reset" if ok else "motor controller NOT reset (see error above)")
    sys.exit(0 if ok else 1)
