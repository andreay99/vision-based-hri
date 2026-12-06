@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe wrist_control.py %*
pause
