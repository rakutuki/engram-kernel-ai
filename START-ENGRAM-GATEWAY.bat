@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"

set "PY_EXE=poc\.venv\Scripts\python.exe"
if not exist "%PY_EXE%" (
    echo [ERROR] Python venv not found at %PY_EXE%
    exit /b 1
)

if not exist "runtime\gateway_config.json" (
    echo [Engram Gateway] runtime\gateway_config.json not found. Running initial Hermes dogfood setup...
    "%PY_EXE%" poc\scripts\setup_hermes_dogfood.py --install-hermes-profile
    if errorlevel 1 (
        echo [ERROR] setup_hermes_dogfood.py failed.
        exit /b 1
    )
)

set "OPEN_UI_FLAG=--open-ui"
set "EXTRA_ARGS="
:parse_args
if "%~1"=="" goto run_gateway
if /I "%~1"=="--no-ui" (
    set "OPEN_UI_FLAG="
) else (
    set "EXTRA_ARGS=!EXTRA_ARGS! %1"
)
shift
goto parse_args

:run_gateway
echo [Engram Gateway] Starting resident NPU First-Line Triage Gateway (config: runtime\gateway_config.json)...
echo [Engram Gateway] Launch Hermes in another terminal with: hermes -p engram-local
"%PY_EXE%" poc\ek_cli.py serve --config-file runtime\gateway_config.json %OPEN_UI_FLAG% %EXTRA_ARGS%
endlocal
