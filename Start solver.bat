@echo off
rem Double-click this file in File Explorer to start the solver and open its page. Close the window to stop it.
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist "solver\.venv\Scripts\python.exe" (
  echo The solver has not been set up yet. See README.md.
  pause
  exit /b 1
)
"solver\.venv\Scripts\python.exe" solver\start.py
if errorlevel 1 (
  echo The solver could not start.
  pause
)
