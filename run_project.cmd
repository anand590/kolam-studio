@echo off
cd /d "%~dp0"
set "FLASK_APP=app:app"
"%~dp0.venv\Scripts\python.exe" -m flask run --host 127.0.0.1 --port 5057 --no-debug
pause
