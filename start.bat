@echo off
cd /d "%~dp0"
set "PY=D:\yolo_env\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
if not exist .env copy .env.example .env >nul
"%PY%" app.py
pause
