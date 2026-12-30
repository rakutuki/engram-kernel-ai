@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"

set "PY_EXE=poc\.venv\Scripts\python.exe"
if not exist "%PY_EXE%" (
    echo [ERROR] Python venv not found at %PY_EXE%
    echo [HINT] Run SETUP-ENGRAM.bat first to initialize the local runtime.
    exit /b 1
)

set "PORT=18080"
set "HOST=127.0.0.1"
set "EXTRA_ARGS="
:parse_args
if "%~1"=="" goto run_server
if /I "%~1"=="--port" (
    set "PORT=%~2"
    set "EXTRA_ARGS=!EXTRA_ARGS! --port %~2"
    shift
    shift
    goto parse_args
)
set "EXTRA_ARGS=!EXTRA_ARGS! %1"
shift
goto parse_args

:run_server
echo ============================================================================
echo  engram-kernel-ai -- Game-Safe Local Roleplay Server (--game-safe)
echo ============================================================================
echo  Hardware Policy : NPU (28L balanced) -^> Intel GPU (28L) -^> CPU (24L slim, ^<=4T, BelowNormal)
echo  Custom API URL  : http://%HOST%:%PORT%/v1
echo  API Key         : any non-empty or empty local string (e.g. engram-local)
echo  Models Endpoint : http://%HOST%:%PORT%/v1/models
echo ============================================================================
"%PY_EXE%" poc\ek_cli.py serve --game-safe --host %HOST% --port %PORT% --mod-shelf runtime\mods_shelf --profile gaming %EXTRA_ARGS%
endlocal
