@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set "PYTHONPATH=%CD%"
set "MPLCONFIGDIR=%CD%\.plot_cache"
echo OpenBMI stage 2 - connect to the existing pilot
echo No recordings are downloaded and no Python packages are installed.
echo.
set "PILOT_OLD_ROOT=%~1"
if not defined PILOT_OLD_ROOT set "PILOT_OLD_ROOT=%~dp0..\openbmi_pilot"
set "PILOT_OLD_ROOT=%PILOT_OLD_ROOT:"=%"
if exist "%PILOT_OLD_ROOT%\.venv\Scripts\python.exe" goto connect
:choose
echo The existing environment was not found at:
echo   "%PILOT_OLD_ROOT%"
echo.
set "PILOT_OLD_ROOT="
set /p "PILOT_OLD_ROOT=Paste the ORIGINAL openbmi_pilot folder path: "
set "PILOT_OLD_ROOT=%PILOT_OLD_ROOT:"=%"
if not defined PILOT_OLD_ROOT goto failed
if not exist "%PILOT_OLD_ROOT%\.venv\Scripts\python.exe" goto no_environment
:connect
"%PILOT_OLD_ROOT%\.venv\Scripts\python.exe" bootstrap_windows.py "%PILOT_OLD_ROOT%\."
if errorlevel 1 goto failed
echo.
echo CONNECTED. The old environment and results are unchanged.
echo Next run 02_CHECK_SOFTWARE.bat.
pause
exit /b 0
:no_environment
echo.
echo ERROR: The selected folder does not contain .venv\Scripts\python.exe.
echo Select the original package folder, or repair its environment with the
echo original 01_SETUP_WINDOWS.bat. Then connect again here.
goto failed
:failed
echo.
echo CONNECTION FAILED. Read the message above and README.md.
pause
exit /b 1
