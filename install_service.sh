#!/usr/bin/env bash
# Install PiCar OS as a systemd service so it starts automatically at boot.
set -euo pipefail
cd "$(dirname "$0")"
# the unit files hard-code this path (ExecStopPost motor reset, boot motor stop)
if [ "$(pwd -P)" != "/home/pi/Documents/project" ]; then
    echo "WARNING: the service files expect the project in /home/pi/Documents/project, not $(pwd -P)." >&2
    echo "         Edit WorkingDirectory/ExecStopPost paths or the motor fail-safe will not run." >&2
fi
sudo cp picar-os.service /etc/systemd/system/picar-os.service
# motor fail-safe at boot: stops a run-away left over from a brownout reboot
sudo cp tools/picar-motor-stop.service /etc/systemd/system/picar-motor-stop.service
sudo systemctl daemon-reload
sudo systemctl enable picar-motor-stop.service
# restart (not just enable --now): an already running PiCar OS would keep the old unit
# settings (Type=notify, WatchdogSec, ExecStopPost) until its next restart
sudo systemctl enable picar-os.service
sudo systemctl restart picar-os.service
echo "PiCar OS is running. Open http://$(hostname -I | awk '{print $1}'):8080 on your phone."
echo "Logs: journalctl -u picar-os -f"
