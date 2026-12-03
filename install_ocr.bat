@echo off
cd /d "%~dp0"
echo Installing photo-reading support...
pip install -r requirements-ocr.txt
echo.
echo Optional: installing the Tesseract program too (needs Windows 10/11 winget).
winget install -e --id UB-Mannheim.TesseractOCR
echo.
echo Done. Close this window, restart the website and try uploading a photo again.
pause
