@echo off
setlocal
cd /d "%~dp0"

if /I "%~1"=="--help" (
    "%~dp0.venv\Scripts\python.exe" "%~dp0main.py" --web --help
    exit /b %errorlevel%
)

set "PYTHONW_EXE=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%PYTHONW_EXE%" (
    set "PYTHONW_EXE=pythonw.exe"
)

start "" "%PYTHONW_EXE%" "%~dp0main.py" --web %*
