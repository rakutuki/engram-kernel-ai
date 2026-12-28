@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "STATUS_ONLY=0"
if /I "%~1"=="--status-only" set "STATUS_ONLY=1"

if exist "%ProgramFiles%\GitHub CLI\gh.exe" set "PATH=%ProgramFiles%\GitHub CLI;%PATH%"

set "VENV_PY=poc\.venv\Scripts\python.exe"
set "GH_READY=0"
set "HF_READY=0"

echo ============================================================================
echo [engram-kernel-ai / reverie-core] GitHub ^& Hugging Face One-Time Auth Setup
echo ============================================================================
echo Credentials stay in local Windows / CLI cache and are never sent to AI chat.
echo.

echo [1/2] Checking GitHub CLI (gh)...
where gh >nul 2>&1
if not errorlevel 1 goto gh_found
if "%STATUS_ONLY%"=="1" goto gh_missing_status

echo   [INFO] Installing GitHub CLI (GitHub.cli) via winget...
winget install --id GitHub.cli -e --accept-source-agreements --accept-package-agreements
if exist "%ProgramFiles%\GitHub CLI\gh.exe" set "PATH=%ProgramFiles%\GitHub CLI;%PATH%"
where gh >nul 2>&1
if not errorlevel 1 goto gh_found
echo   [ERROR] Could not find gh.exe after winget install.
goto check_hf

:gh_missing_status
echo   [MISSING] GitHub CLI (gh) is not installed yet.
goto check_hf

:gh_found
gh auth status -h github.com >nul 2>&1
if errorlevel 1 goto gh_need_login
set "GH_USER=authenticated"
for /f "delims=" %%U in ('gh api user --jq .login 2^>nul') do set "GH_USER=%%U"
echo   [OK] GitHub CLI authenticated (account: %GH_USER%).
set "GH_READY=1"
goto check_hf

:gh_need_login
if "%STATUS_ONLY%"=="1" goto gh_need_login_status
echo   [ACTION] Launching browser OAuth sign-in for GitHub (repo scope)...
gh auth login --web -p https -h github.com -s repo,read:org
gh auth status -h github.com >nul 2>&1
if errorlevel 1 goto gh_login_failed
set "GH_READY=1"
echo   [OK] GitHub CLI sign-in succeeded.
goto check_hf

:gh_need_login_status
echo   [NEED_AUTH] GitHub CLI is installed, but not signed in yet.
goto check_hf

:gh_login_failed
echo   [ERROR] GitHub CLI sign-in did not complete.

:check_hf
echo.
echo [2/2] Checking Hugging Face Write Token (huggingface_hub)...
if exist "%VENV_PY%" goto run_hf_check
echo   [ERROR] Virtual environment not found at %VENV_PY%. Run SETUP-ENGRAM.bat first.
goto summary

:run_hf_check
"%VENV_PY%" -c "import sys, huggingface_hub as hf; tok=hf.get_token(); sys.exit(2) if not tok else None; info=hf.whoami(token=tok); role=(info.get('auth',{}).get('accessToken',{}).get('role') or 'unknown'); print('  [OK] Hugging Face authenticated (account:', info.get('name'), 'role:', str(role)+')'); sys.exit(0 if str(role).lower() in ('write','finegrained','admin') else 3)" 2>nul
set "HF_RC=%ERRORLEVEL%"
if "%HF_RC%"=="0" goto hf_ok
if "%STATUS_ONLY%"=="1" goto hf_status_not_ready

echo   [ACTION] Create a Write token at https://huggingface.co/settings/tokens
echo            and paste it below (input is hidden):
"%VENV_PY%" -c "from huggingface_hub import login, whoami; login(add_to_git_credential=False); info=whoami(); print('  [OK] Hugging Face sign-in succeeded (account:', info.get('name'), ')')"
if not errorlevel 1 set "HF_READY=1"
goto summary

:hf_ok
set "HF_READY=1"
goto summary

:hf_status_not_ready
if "%HF_RC%"=="3" echo   [NEED_WRITE_TOKEN] Cached Hugging Face token is read-only (Write permission required).
if not "%HF_RC%"=="3" echo   [NEED_AUTH] Hugging Face Write token is not cached yet.

:summary
echo.
echo ============================================================================
echo Auth Readiness Summary
echo   GitHub CLI (gh)      : %GH_READY% (1=READY, 0=NOT_READY)
echo   Hugging Face (Write) : %HF_READY% (1=READY, 0=NOT_READY)
echo ============================================================================
if "%GH_READY%"=="1" if "%HF_READY%"=="1" goto all_ready
if "%STATUS_ONLY%"=="0" pause
exit /b 2

:all_ready
echo [READY] Both GitHub and Hugging Face write sessions are active.
if "%STATUS_ONLY%"=="0" pause
exit /b 0
