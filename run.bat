@echo off
cd /d "%~dp0"
echo === Installing requirements (first run takes a few minutes) ===
pip install -r requirements.txt
echo.
echo === Installing photo-reading support (optional) ===
pip install -r requirements-ocr.txt
if errorlevel 1 echo Photo reading could not be installed. Everything else will still work.
echo.
echo === Starting the website: open http://127.0.0.1:5000 ===
python app\app.py
pause
