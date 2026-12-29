@echo off
setlocal
cd /d "%~dp0"
set "PY=python"
if exist "%USERPROFILE%\anaconda3\python.exe" (
    set "PY=%USERPROFILE%\anaconda3\python.exe"
    set "PATH=%USERPROFILE%\anaconda3;%USERPROFILE%\anaconda3\Library\bin;%PATH%"
)
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
set "PYTHONUTF8=1"
"%PY%" -c "import numpy,sys; print(sys.executable);print('numpy',numpy.__version__)"
if errorlevel 1 goto error
if "%~1"=="" (
    "%PY%" main.py demo --open
) else (
    "%PY%" main.py %*
)
if errorlevel 1 goto error
exit /b 0
:error
echo See README.md for a Python 3.11 environment and troubleshooting.
pause
exit /b 1
