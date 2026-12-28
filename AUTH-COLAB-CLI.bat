@echo off
chcp 65001 >nul
echo ============================================================================
echo [engram-kernel-ai] Google Colab CLI One-Time OAuth2 Sign-In ^& CU Balance Check
echo ============================================================================
echo 初回実行時は表示される URL をブラウザで開いて Google アカウントでログインし、
echo 表示された認可コードをこのウィンドウに貼り付けて Enter を押してください。
echo （2回目以降はキャッシュ済みトークンで即座に残り CU 残高が表示されます）
echo.
"%USERPROFILE%\.local\bin\colab.exe" --auth=oauth2 usage
echo.
pause
