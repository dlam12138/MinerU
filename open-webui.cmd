@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\mineru-webui.exe" (
    echo MinerU WebUI was not found in .venv.
    echo Create the environment and install the project from this directory first.
    pause
    exit /b 1
)
".venv\Scripts\mineru-webui.exe" --open-browser
if errorlevel 1 pause
endlocal
