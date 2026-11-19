@echo off
rem Live captions overlay - Granite Speech 5.0 TurboCTC
setlocal
cd /d "%~dp0"
".venv\Scripts\pythonw.exe" captions.py %*
