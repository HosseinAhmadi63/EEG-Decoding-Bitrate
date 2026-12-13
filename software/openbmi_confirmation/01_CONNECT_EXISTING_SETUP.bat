@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set "PYTHONPATH=%CD%"
set "MPLCONFIGDIR=%CD%\.plot_cache"
echo OpenBMI confirmation - connect to the completed stage-2 setup
echo This step installs no packages and downloads no EEG recordings.
set "CONFIRM_STAGE2_ROOT=%~1"
if not defined CONFIRM_STAGE2_ROOT set "CONFIRM_STAGE2_ROOT=%~dp0..\openbmi_stage2"
set "CONFIRM_STAGE2_ROOT=%CONFIRM_STAGE2_ROOT:"=%"
if exist "%CONFIRM_STAGE2_ROOT%\_python_path.txt" goto interpreter
:choose
echo The existing stage-2 connection was not found at:
echo   "%CONFIRM_STAGE2_ROOT%"
set "CONFIRM_STAGE2_ROOT="
set /p "CONFIRM_STAGE2_ROOT=Paste the EXISTING openbmi_stage2 folder path: "
set "CONFIRM_STAGE2_ROOT=%CONFIRM_STAGE2_ROOT:"=%"
if not defined CONFIRM_STAGE2_ROOT goto failed
if not exist "%CONFIRM_STAGE2_ROOT%\_python_path.txt" goto no_environment
:interpreter
set "PILOT_PY="
set /p "PILOT_PY="<"%CONFIRM_STAGE2_ROOT%\_python_path.txt"
if not defined PILOT_PY goto no_environment
if not exist "%PILOT_PY%" goto no_environment
"%PILOT_PY%" confirmation_bootstrap.py "%CONFIRM_STAGE2_ROOT%\."
if errorlevel 1 goto failed
echo.
echo CONNECTED. Next run 02_CHECK_SOFTWARE.bat.
pause
exit /b 0
:no_environment
echo The selected stage-2 folder does not contain a usable existing Python path.
echo Run its original connection step first, then reconnect this package.
goto failed
:failed
echo CONNECTION FAILED. Read the message above. Keep the earlier data and results.
pause
exit /b 1
