@echo off
cd /d "%~dp0"
set GLOG_minloglevel=2
set TF_CPP_MIN_LOG_LEVEL=2
if not exist ".venv\Scripts\python.exe" (
    echo [INFO] Environment .venv belum ada. Menjalankan setup.bat dulu...
    call setup.bat
)
echo ============================================================
echo   ASL Alphabet Translator - Lightweight Web App (iVCam Ready)
echo   Buka di browser: http://localhost:8000
echo ============================================================
start "" "http://localhost:8000"
".venv\Scripts\python.exe" app_web.py
pause
