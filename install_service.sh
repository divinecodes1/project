#!/usr/bin/env bash
# Install PiCar OS as a systemd service so it starts automatically at boot.
set -euo pipefail
cd "$(dirname "$0")"
sudo cp picar-os.service /etc/systemd/system/picar-os.service
sudo systemctl daemon-reload
sudo systemctl enable --now picar-os.service
echo "PiCar OS is running. Open http://$(hostname -I | awk '{print $1}'):8080 on your phone."
echo "Logs: journalctl -u picar-os -f"
