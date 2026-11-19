@echo off
rem Same, but keeps a console window so you can see errors / debug output.
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" captions.py %*
pause
