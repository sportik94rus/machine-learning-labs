@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" p3_predict.py %*
pause
