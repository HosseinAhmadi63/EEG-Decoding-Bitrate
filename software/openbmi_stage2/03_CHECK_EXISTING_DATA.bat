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

echo Checking existing recordings and cache locations for the full experiment...
"%PILOT_PY%" -m openbmi_pilot plan --config configs/full.yaml
if errorlevel 1 goto failed
echo Validating reusable source/reference-epoch caches...
"%PILOT_PY%" -m openbmi_pilot audit --config configs/full.yaml
if errorlevel 1 goto failed
echo Review the cache-reuse counts above. No download has been attempted.
echo Audit details: results\experiment2\cache_reuse_audit.json
echo Next run 04_RUN_REAL_CHECK.bat.

echo.
echo COMPLETE.
pause
exit /b 0
:missing_connection
echo ERROR: Connect to the existing pilot first with 01_CONNECT_EXISTING_PILOT.bat.
echo Keep the original folder and its Python environment available.
goto failed
:failed
echo.
echo The command did not complete. Read the error above and run.log.
echo Rerun the same launcher after addressing the message; valid work is resumed.
echo See README.md for recovery and results-bundle instructions.
pause
exit /b 1
