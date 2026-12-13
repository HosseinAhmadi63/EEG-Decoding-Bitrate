@echo off
setlocal DisableDelayedExpansion
pushd "%~dp0"
if errorlevel 1 goto no_workspace

chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUNBUFFERED=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "MNE_DONTWRITE_HOME=true"
set "MPLBACKEND=Agg"
set "MPLCONFIGDIR=%CD%\.plot_cache"
set "OMP_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "NUMEXPR_NUM_THREADS=1"

if not exist "topography_cli.py" goto missing_files
if not defined OPENBMI_CONFIRMATION_DIR set "OPENBMI_CONFIRMATION_DIR=%~dp0..\openbmi_confirmation"
for %%D in ("%OPENBMI_CONFIRMATION_DIR%") do set "CONFIRMATION_DIR=%%~fD"

if not exist "%CONFIRMATION_DIR%\openbmi_pilot\confirmation_pipeline.py" goto missing_confirmation
if not exist "%CONFIRMATION_DIR%\_python_path.txt" goto missing_python
set "TOPO_PY="
set /p "TOPO_PY="<"%CONFIRMATION_DIR%\_python_path.txt"
if not defined TOPO_PY goto missing_python
if not exist "%TOPO_PY%" goto missing_python

echo Confirmation folder: "%CONFIRMATION_DIR%"
if /i "%~1"=="check" goto check_setup
if /i "%~1"=="run" goto run_topography
if /i "%~1"=="bundle" goto bundle_results
goto missing_files

:check_setup
echo Checking the existing Python, recordings, and frozen confirmation inputs.
"%TOPO_PY%" "%CD%\topography_cli.py" check --confirmation "%CONFIRMATION_DIR%"
if errorlevel 1 goto failed
echo Next run 02_RUN_TOPOGRAPHY.bat.
goto done

:run_topography
echo Replaying the frozen codec and receiver on existing EEG.
echo The run saves checkpoints in this topography folder.
if not "%~2"=="" goto run_with_workers
"%TOPO_PY%" "%CD%\topography_cli.py" run --confirmation "%CONFIRMATION_DIR%"
if errorlevel 1 goto failed
goto run_done

:run_with_workers
"%TOPO_PY%" "%CD%\topography_cli.py" run --confirmation "%CONFIRMATION_DIR%" --workers "%~2"
if errorlevel 1 goto failed

:run_done
echo Topography analysis finished. Next run 03_PACKAGE_RESULTS.bat.
goto done

:bundle_results
echo Packaging completed topography results.
"%TOPO_PY%" "%CD%\topography_cli.py" bundle --confirmation "%CONFIRMATION_DIR%"
if errorlevel 1 goto failed
echo Results archive: "%CD%\results\topography\bring_back_topography_results.zip"
goto done

:done
echo.
echo COMPLETE.
popd
pause
exit /b 0

:missing_files
echo ERROR: Fully extract the topography ZIP and run a numbered launcher.
goto failed

:missing_confirmation
echo ERROR: No completed confirmation package was found at:
echo "%CONFIRMATION_DIR%"
echo Place the extracted topography folder beside openbmi_confirmation.
echo For a different location, see OPENBMI_CONFIRMATION_DIR in START_HERE.txt.
goto failed

:missing_python
echo ERROR: The recorded Python interpreter is missing or no longer reachable.
echo Keep the original confirmation folder and its existing Python environment.
echo Read the setup recovery instructions in START_HERE.txt.
goto failed

:failed
echo.
echo The command did not complete. Read the error above and START_HERE.txt.
echo Keep the existing data and topography results, then rerun this step after fixing the error.
popd
pause
exit /b 1

:no_workspace
echo ERROR: Windows could not open the extracted topography folder.
echo Fully extract the ZIP to a writable folder and run the numbered launcher again.
pause
exit /b 1
