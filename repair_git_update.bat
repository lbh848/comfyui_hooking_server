@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "REPAIR_SCRIPT=%~dp0src\packaging\windows\repair_git_update.ps1"
set "NO_PAUSE="
set "FORCE_FLAG="

:parse_args
if "%~1"=="" goto :args_done
if /i "%~1"=="--no-pause" set "NO_PAUSE=1"
if /i "%~1"=="--force" set "FORCE_FLAG=-Force"
if /i "%~1"=="-Force" set "FORCE_FLAG=-Force"
shift
goto :parse_args
:args_done

echo Repairing Git update connection for Comfy Workshop...
echo.
if not exist "%REPAIR_SCRIPT%" (
    echo [ERROR] Repair script not found: "%REPAIR_SCRIPT%"
    echo Keep this BAT file in the project folder, next to src.
    echo.
    if not defined NO_PAUSE pause
    exit /b 1
)

REM Keep the remaining block parenthesized so cmd.exe parses it into memory before git checkout can update this BAT file.
(
    "%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "%REPAIR_SCRIPT%" %FORCE_FLAG%
    if errorlevel 1 (
        echo.
        echo [ERROR] Git update repair failed. See the error above.
        echo.
        if not defined NO_PAUSE pause
        "%SystemRoot%\System32\cmd.exe" /c exit /b 1
    ) else (
        echo.
        echo [OK] Git update repair complete.
        echo Start Comfy Workshop and run Updates / Sequential Update once to sync workflows, nodes, and models.
        echo.
        if not defined NO_PAUSE pause
        "%SystemRoot%\System32\cmd.exe" /c exit /b 0
    )
)
