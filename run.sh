#!/usr/bin/env bash
# Start PiCar OS. Extra arguments are passed through, e.g. ./run.sh --simulate
cd "$(dirname "$0")"
exec python3 -m picar_os "$@"
