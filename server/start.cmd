@echo off
rem Double-click or run from cmd/PowerShell: starts the Starfish live server (CPU).
rem Then open http://127.0.0.1:8765/live.html
cd /d "%~dp0"
python server.py %*
pause
