@echo off
setlocal

cd /d "%~dp0"

set "PYW_EXE=poc\.venv\Scripts\pythonw.exe"
if not exist "%PYW_EXE%" (
    echo [ERROR] Python windowless runtime not found at %PYW_EXE%
    exit /b 1
)

start "" "%PYW_EXE%" "poc\poc_a_router\ek_tray.pyw" --enable-hotkeys %*
endlocal
exit /b 0
