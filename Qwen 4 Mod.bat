@echo off
rem Double-click to install Qwen 4 Mod the first time, and to start it afterwards.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
if errorlevel 1 pause
