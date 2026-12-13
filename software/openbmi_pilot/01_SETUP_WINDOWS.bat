@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
echo OpenBMI pilot - private Windows Python setup
echo.
if exist ".venv\Scripts\python.exe" goto install
set "PILOT_LAUNCH="
py -3.12 -c "import struct; assert struct.calcsize('P') == 8" >nul 2>&1
if not errorlevel 1 set "PILOT_LAUNCH=py -3.12"
if defined PILOT_LAUNCH goto create
py -3.11 -c "import struct; assert struct.calcsize('P') == 8" >nul 2>&1
if not errorlevel 1 set "PILOT_LAUNCH=py -3.11"
if defined PILOT_LAUNCH goto create
python -c "import sys,struct; assert sys.version_info[:2] in [(3,11),(3,12)] and struct.calcsize('P') == 8" >nul 2>&1
if not errorlevel 1 set "PILOT_LAUNCH=python"
if defined PILOT_LAUNCH goto create
echo ERROR: Install 64-bit Python 3.12 or 3.11 from python.org first.
echo Enable the Python launcher during installation. Then run this file again.
goto failed
:create
%PILOT_LAUNCH% -m venv .venv
if errorlevel 1 goto failed
:install
set "PILOT_PY=%CD%\.venv\Scripts\python.exe"
"%PILOT_PY%" -c "import sys,struct; assert sys.version_info[:2] in [(3,11),(3,12)] and struct.calcsize('P') == 8; print(sys.version)"
if errorlevel 1 goto failed
if not exist "wheelhouse\*.whl" goto online
"%PILOT_PY%" -c "import sys; assert sys.version_info[:2] == (3,12)" >nul 2>&1
if errorlevel 1 goto online
echo Installing supplied Windows Python 3.12 wheels without contacting PyPI...
"%PILOT_PY%" -m pip install --no-index --find-links wheelhouse setuptools wheel
if errorlevel 1 goto failed
"%PILOT_PY%" -m pip install --no-index --find-links wheelhouse -r requirements.txt
if errorlevel 1 goto failed
goto package
:online
echo Installing pinned packages from PyPI. Internet access is required...
"%PILOT_PY%" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 goto failed
"%PILOT_PY%" -m pip install -r requirements.txt
if errorlevel 1 goto failed
:package
"%PILOT_PY%" -m pip install -e . --no-deps --no-build-isolation
if errorlevel 1 goto failed
"%PILOT_PY%" -m pip check
if errorlevel 1 goto failed
echo.
echo SETUP COMPLETE. Next run 02_CHECK_SOFTWARE.bat.
pause
exit /b 0
:failed
echo.
echo SETUP FAILED. Read the error above and README.md troubleshooting.
echo This window will stay open so the message can be copied.
pause
exit /b 1
