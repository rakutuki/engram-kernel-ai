@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"

set "PY_EXE=poc\.venv\Scripts\python.exe"
if not exist "%PY_EXE%" (
    echo [ERROR] Python venv not found at %PY_EXE%
    exit /b 1
)

if not exist "runtime\gateway_config.json" (
    echo [ERROR] runtime\gateway_config.json not found. Configure upstream B70 first.
    exit /b 1
)

echo [Stage-14A B70 Overnight Batch] Resumable live teacher synthesis (concurrency=2, target=3000) + auto bundle repack...
echo [Stage-14A B70 Overnight Batch] Safe to Ctrl+C at any time; completed responses are checkpointed in poc\.cache\stage14_colab_bundle\b70_live_teacher.jsonl
"%PY_EXE%" poc\scripts\stage14_generate_b70_teacher_data.py --live-b70 --target-live-count 3000 --total-corpus 3000 --concurrency 2 --repack-bundle %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo [ERROR] Stage-14A B70 batch exited with code %RC%.
    exit /b %RC%
)
echo [Stage-14A B70 Overnight Batch] Completed and repacked poc\.cache\stage14_colab_bundle\stage14_colab_bundle.zip
endlocal
