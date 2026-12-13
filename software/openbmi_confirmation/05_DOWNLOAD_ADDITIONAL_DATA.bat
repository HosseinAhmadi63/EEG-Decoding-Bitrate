@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set OMP_NUM_THREADS=2
set OPENBLAS_NUM_THREADS=2
set MKL_NUM_THREADS=2
set NUMEXPR_NUM_THREADS=2
set "PYTHONPATH=%CD%"
set "MPLCONFIGDIR=%CD%\.plot_cache"
if not exist "_python_path.txt" goto missing_connection
set "PILOT_PY="
set /p "PILOT_PY="<"_python_path.txt"
if not defined PILOT_PY goto missing_connection
if not exist "%PILOT_PY%" goto missing_connection

echo Downloading only missing additional files for participants 11-54.
echo Both sessions and MI, SSVEP, ERP: 264 files before any valid local reuse.
echo Existing development data and prior results are not overwritten.
echo Partial downloads are retained for restart; rerun this launcher after interruption.
"%PILOT_PY%" -m openbmi_pilot download --config configs/full.yaml
if errorlevel 1 goto failed
echo Additional download finished. Next run 06_RUN_CONFIRMATION.bat.

echo.
echo COMPLETE.
pause
exit /b 0
:missing_connection
echo ERROR: Run 01_CONNECT_EXISTING_SETUP.bat first.
echo Keep both earlier experiment folders and their existing Python environment.
goto failed
:failed
echo.
echo The command did not complete. Read the error above and the confirmation run.log.
echo Keep all data and results. After fixing the reported problem, rerun this launcher.
echo See START_HERE.txt and README.md for the recovery steps.
pause
exit /b 1
