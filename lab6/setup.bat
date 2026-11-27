@echo off
cd /d "%~dp0"
python -m venv --system-site-packages .venv
if errorlevel 1 goto end
".venv\Scripts\python.exe" -m pip install -r requirements.txt
:end
pause
