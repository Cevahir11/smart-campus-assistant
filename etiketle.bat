@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set CAMPUS_FEED=gtu
echo Test C etiketleme ekrani: http://127.0.0.1:5000/label  (kapatmak icin bu pencereyi kapatin)
start "" http://127.0.0.1:5000/label
".venv\Scripts\python.exe" run.py
pause
