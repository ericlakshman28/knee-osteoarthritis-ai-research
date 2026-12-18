#!/bin/bash
# Knee OA grader - offline launcher for Mac. Double-click to start (first time: right-click > Open).
cd "$(dirname "$0")"
PY=""
for c in python3.12 python3.11 python3.10 python3.13 python3; do
  if command -v $c >/dev/null 2>&1 && $c -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)'; then PY=$c; break; fi
done
if [ -z "$PY" ]; then
  echo "Python 3.10 or newer is needed. Install it from https://www.python.org/downloads/ then double-click this file again."
  read -p "Press Enter to close."; exit 1
fi
if [ ! -d .venv ]; then echo "Setting up (first run only)..."; $PY -m venv .venv || { read -p "Could not create the environment. Press Enter."; exit 1; }; fi
source .venv/bin/activate
if [ ! -f .venv/installed.txt ]; then
  echo "Installing the required packages (first run only, about 5 minutes)..."
  python -m pip install --upgrade pip && python -m pip install -r requirements.txt && echo ok > .venv/installed.txt \
    || { read -p "Installation failed: check the internet connection, then try again. Press Enter."; exit 1; }
fi
python run_offline.py
read -p "Press Enter to close."
