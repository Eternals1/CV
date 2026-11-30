@echo off
cd /d "%~dp0"
set GLOG_minloglevel=2
set TF_CPP_MIN_LOG_LEVEL=2
if not exist ".venv\Scripts\python.exe" (
    echo [INFO] Environment .venv belum ada. Menjalankan setup.bat dulu...
    call setup.bat
)
echo ============================================================
echo   ASL Alphabet Translator - Desktop Webcam App (OpenCV)
echo   Controls: [M] Switch Model | [F] Flip Input | [C] Clear | [Q] Quit
echo ============================================================
".venv\Scripts\python.exe" app_webcam.py %*
pause
