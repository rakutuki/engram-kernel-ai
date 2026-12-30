@echo off
echo ============================================================================
echo [engram-kernel-ai] Google Colab CLI One-Time OAuth2 Sign-In ^& CU Balance Check
echo ============================================================================
echo On first run, open the displayed URL in your browser, sign in with your
echo Google account, paste the authorization code into this window, and press Enter.
echo (Subsequent runs use the cached token to show your remaining CU balance.)
echo.
"%USERPROFILE%\.local\bin\colab.exe" --auth=oauth2 usage
echo.
pause
