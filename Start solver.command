#!/bin/bash
# Double-click this file in Finder to start the solver and open its page. Close the window to stop it.
cd "$(dirname "$0")" || exit 1
if [ ! -x solver/.venv/bin/python ]; then
  echo "The solver has not been set up yet. See README.md."
  read -r -p "Press Return to close. "
  exit 1
fi
solver/.venv/bin/python solver/start.py || read -r -p "The solver could not start. Press Return to close. "
