@echo off
setlocal EnableExtensions

cd /d "%~dp0"

set "VERIFY_ONLY=0"
set "SKIP_DOWNLOAD=0"
set "SKIP_WARMUP=0"
set "WITH_STUDIO=0"
set "UPGRADE_DEPS=0"
set "RECREATE_VENV=0"
set "NON_INTERACTIVE=0"
set "EXPLICIT_PY="
set "EXIT_CODE=0"
set "MODELS_STATUS=unknown"
set "DEVICE_STATUS=skipped"

:parse_args
if "%~1"=="" goto args_done
if /I "%~1"=="--verify-only" (
    set "VERIFY_ONLY=1"
) else if /I "%~1"=="--skip-download" (
    set "SKIP_DOWNLOAD=1"
) else if /I "%~1"=="--skip-warmup" (
    set "SKIP_WARMUP=1"
) else if /I "%~1"=="--with-studio" (
    set "WITH_STUDIO=1"
) else if /I "%~1"=="--upgrade-deps" (
    set "UPGRADE_DEPS=1"
) else if /I "%~1"=="--recreate-venv" (
    set "RECREATE_VENV=1"
) else if /I "%~1"=="--non-interactive" (
    set "NON_INTERACTIVE=1"
) else if /I "%~1"=="--python" (
    if "%~2"=="" (
        echo [ERROR] --python requires an executable path argument.
        set "EXIT_CODE=1"
        goto finish
    )
    set "EXPLICIT_PY=%~2"
    shift
) else (
    echo [ERROR] Unknown option: %~1
    set "EXIT_CODE=1"
    goto finish
)
shift
goto parse_args

:args_done
echo ========================================================================
echo engram-kernel-ai Setup (idempotent, non-destructive)
echo ========================================================================

rem --- Step 1: Locate Python 3.11-3.13 (supports --python, py -0p vendor tags, uv) ---
echo.
echo [Step 1/4] Locating Python 3.11 - 3.13...
set "SYS_PY_EXE="

if defined EXPLICIT_PY (
    call :verify_python_exe "%EXPLICIT_PY%"
    if not defined SYS_PY_EXE (
        echo [ERROR] --python target is not a valid Python 3.11 - 3.13 executable.
        set "EXIT_CODE=1"
        goto finish
    )
)

if not defined SYS_PY_EXE call :try_py_tag -3.12
if not defined SYS_PY_EXE call :try_py_tag -3.11
if not defined SYS_PY_EXE call :try_py_tag -3.13

if not defined SYS_PY_EXE if exist "poc\scripts\find_compatible_python.py" (
    for /f "usebackq delims=" %%P in (`py "poc\scripts\find_compatible_python.py" 2^>nul`) do (
        if not defined SYS_PY_EXE call :verify_python_exe "%%P"
    )
)
if not defined SYS_PY_EXE if exist "poc\scripts\find_compatible_python.py" (
    for /f "usebackq delims=" %%P in (`python "poc\scripts\find_compatible_python.py" 2^>nul`) do (
        if not defined SYS_PY_EXE call :verify_python_exe "%%P"
    )
)
if not defined SYS_PY_EXE call :scan_vendor_and_uv_python
if not defined SYS_PY_EXE (
    for /f "usebackq delims=" %%P in (`python -c "import sys; print(sys.executable)" 2^>nul`) do (
        if not defined SYS_PY_EXE call :verify_python_exe "%%P"
    )
)

if defined SYS_PY_EXE (
    call :print_found_python
) else (
    if "%VERIFY_ONLY%"=="1" (
        echo [WARN] System Python 3.11-3.13 not found ^(will check poc\.venv^).
    ) else if exist "poc\.venv\Scripts\python.exe" (
        echo [WARN] System Python 3.11-3.13 not found; keeping existing poc\.venv.
    ) else (
        echo [ERROR] Python 3.11 - 3.13 is required to create poc\.venv.
        set "EXIT_CODE=1"
        goto finish
    )
)

rem --- Step 2: Check / prepare poc\.venv ---
echo.
echo [Step 2/4] Checking virtual environment ^(poc\.venv^)...
set "VENV_DIR=poc\.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"

if "%VERIFY_ONLY%"=="1" (
    if exist "%VENV_PY%" (
        echo [OK] Existing virtual environment verified ^(no changes made^).
    ) else (
        echo [ERROR] Virtual environment not found at %VENV_PY%.
        set "EXIT_CODE=1"
        goto finish
    )
    goto step3
)

if exist "%VENV_PY%" (
    if "%RECREATE_VENV%"=="1" (
        if not defined SYS_PY_EXE (
            echo [ERROR] Cannot recreate poc\.venv without system Python 3.11-3.13.
            set "EXIT_CODE=1"
            goto finish
        )
        echo [INFO] --recreate-venv specified. Removing and recreating %VENV_DIR%...
        rmdir /s /q "%VENV_DIR%"
        if exist "%VENV_DIR%" (
            echo [ERROR] Failed to remove %VENV_DIR%.
            set "EXIT_CODE=1"
            goto finish
        )
        call :create_and_install_venv
        if errorlevel 1 (
            set "EXIT_CODE=1"
            goto finish
        )
    ) else if "%UPGRADE_DEPS%"=="1" (
        echo [INFO] --upgrade-deps specified. Updating dependencies in %VENV_DIR%...
        call :install_deps
        if errorlevel 1 (
            set "EXIT_CODE=1"
            goto finish
        )
    ) else (
        echo [OK] Existing virtual environment preserved ^(pass --upgrade-deps or --recreate-venv to modify^).
    )
) else (
    if not defined SYS_PY_EXE (
        echo [ERROR] Cannot create poc\.venv without system Python 3.11-3.13.
        set "EXIT_CODE=1"
        goto finish
    )
    echo [INFO] Creating %VENV_DIR%...
    call :create_and_install_venv
    if errorlevel 1 (
        set "EXIT_CODE=1"
        goto finish
    )
)

:step3
rem --- Step 3: Check local models and config ---
echo.
echo [Step 3/4] Checking local core models and runtime config...
set "CHECK_ARGS=--check"
if "%VERIFY_ONLY%"=="1" set "CHECK_ARGS=--check --no-init-config"

"%VENV_PY%" "poc\scripts\bootstrap_models.py" %CHECK_ARGS%
set "CHECK_RC=%ERRORLEVEL%"

if "%CHECK_RC%"=="0" (
    set "MODELS_STATUS=ready"
    echo [OK] Core model files are present.
) else if "%CHECK_RC%"=="2" (
    set "MODELS_STATUS=missing"
    if "%VERIFY_ONLY%"=="1" (
        echo [WARN] Core model files are missing ^(verify-only mode: skipping download^).
    ) else if "%SKIP_DOWNLOAD%"=="1" (
        echo [WARN] Core model files are missing ^(--skip-download: skipping download^).
    ) else (
        echo [INFO] Downloading default balanced profile via bootstrap_models.py...
        "%VENV_PY%" "poc\scripts\bootstrap_models.py" --download --profile balanced
        if errorlevel 1 (
            echo [ERROR] Model download failed.
            set "EXIT_CODE=1"
            goto finish
        )
        set "MODELS_STATUS=downloaded"
        echo [OK] Balanced core profile downloaded.
    )
) else (
    echo [ERROR] bootstrap_models.py --check failed with exit code %CHECK_RC%.
    set "EXIT_CODE=%CHECK_RC%"
    goto finish
)

rem --- Step 4: Silent 0-popup device probe ---
echo.
echo [Step 4/4] Device probe...
if "%SKIP_WARMUP%"=="1" (
    set "DEVICE_STATUS=skipped"
    echo [OK] Skipped ^(--skip-warmup^).
) else (
    "%VENV_PY%" -c "import sys; sys.path.insert(0, 'poc'); import openvino as ov; devs=list(ov.Core().available_devices); has_dr=__import__('importlib.util').util.find_spec('poc_a_router.device_resolver') is not None; print('[OK] Available OpenVINO devices:', ', '.join(devs) if devs else 'none', '(device_resolver ready)' if has_dr else '')"
    if errorlevel 1 (
        set "DEVICE_STATUS=probe_failed"
        echo [WARN] Device probe returned a non-zero exit code.
    ) else (
        set "DEVICE_STATUS=ok"
    )
)

echo.
echo ========================================================================
echo Setup Summary
echo   Python venv  : %VENV_PY%
echo   Models       : %MODELS_STATUS%
echo   Device probe : %DEVICE_STATUS%
echo   Next command : START-ENGRAM-TRAY.bat
echo ========================================================================
goto finish

:print_found_python
set "SYS_PY_VER=3.x"
for /f "usebackq delims=" %%V in (`"%SYS_PY_EXE%" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')" 2^>nul`) do set "SYS_PY_VER=%%V"
echo [OK] Found compatible Python %SYS_PY_VER%
exit /b 0

:verify_python_exe
if "%~1"=="" exit /b 0
if not exist "%~1" exit /b 0
"%~1" -c "import sys; sys.exit(0 if (3,11)<=sys.version_info[:2]<=(3,13) else 1)" >nul 2>&1
if not errorlevel 1 set "SYS_PY_EXE=%~1"
exit /b 0

:try_py_tag
for /f "usebackq delims=" %%P in (`py %~1 -c "import sys; print(sys.executable)" 2^>nul`) do (
    if not defined SYS_PY_EXE call :verify_python_exe "%%P"
)
exit /b 0

:scan_vendor_and_uv_python
if exist "poc\scripts\find_compatible_python.ps1" (
    for /f "usebackq delims=" %%P in (`powershell.exe -NoProfile -ExecutionPolicy Bypass -File "poc\scripts\find_compatible_python.ps1" 2^>nul`) do (
        if not defined SYS_PY_EXE call :verify_python_exe "%%P"
    )
)
exit /b 0

:create_and_install_venv
"%SYS_PY_EXE%" -m venv "%VENV_DIR%"
if errorlevel 1 (
    echo [ERROR] Failed to create virtual environment at %VENV_DIR%.
    exit /b 1
)
call :install_deps
exit /b %ERRORLEVEL%

:install_deps
"%VENV_PY%" -m pip install --upgrade pip
if errorlevel 1 exit /b 1
"%VENV_PY%" -m pip install -r "requirements-runtime.txt"
if errorlevel 1 exit /b 1
if "%WITH_STUDIO%"=="1" (
    echo [INFO] Installing optional Studio dependencies ^(requirements-studio-optional.txt^)...
    "%VENV_PY%" -m pip install -r "requirements-studio-optional.txt"
    if errorlevel 1 exit /b 1
)
exit /b 0

:finish
if "%NON_INTERACTIVE%"=="0" (
    if "%VERIFY_ONLY%"=="0" (
        echo.
        pause
    )
)
endlocal & exit /b %EXIT_CODE%
