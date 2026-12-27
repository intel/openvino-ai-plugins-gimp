@echo off
set MODEL_SETUP=0
set DEFAULT_GIMP_VERSION=3.2

REM Parse arguments
:parse_args
if "%~1"=="" goto args_done
if /I "%~1"=="-i" (
    set MODEL_SETUP=1
    shift /1
    goto parse_args
)
if /I "%~1"=="--install_models" (
    set MODEL_SETUP=1
    shift /1
    goto parse_args
)
if /I "%~1"=="--gimp-version" (
    if "%~2"=="" (
        echo --gimp-version needs a value, e.g. --gimp-version 3.2
        exit /b 1
    )
    set "GIMP_VERSION=%~2"
    shift /1
    shift /1
    goto parse_args
)
echo Invalid option: %1
echo Usage: install.bat [-i ^| --install_models] [--gimp-version X.Y]
echo   -i, --install_models   run the interactive model setup after installing
echo   --gimp-version X.Y     GIMP version to install the plugins for (e.g. 3.0 or 3.2).
echo                          Detected automatically if not given.
exit /b 1
:args_done

REM Find the GIMP version (major.minor) the plugins are installed for
if not defined GIMP_VERSION (
    call :detect_gimp_version
    if defined GIMP_VERSION (
        call echo Detected GIMP %%GIMP_VERSION%%
    ) else (
        set "GIMP_VERSION=%DEFAULT_GIMP_VERSION%"
        echo Could not detect the installed GIMP version, assuming GIMP %DEFAULT_GIMP_VERSION%.
        echo Use --gimp-version X.Y to choose a different version.
    )
)
echo %GIMP_VERSION%| findstr /r "^3\.[0-9][0-9]*$" >nul || (
    echo Invalid GIMP version: %GIMP_VERSION% ^(expected major.minor, e.g. 3.2^)
    exit /b 1
)
set "PLUGIN_DIR=%APPDATA%\GIMP\%GIMP_VERSION%\plug-ins"

REM Get the directory of the currently executing script
set script_dir=%~dp0

REM Remove the trailing backslash
set script_dir=%script_dir:~0,-1%

REM Get the current working directory
set "current_dir=%cd%"
set VENV_ACTIVE=0

REM Compare the directories
if /i "%script_dir%"=="%current_dir%" (
    REM If they are the same, move up one directory
    cd ..
) else (
    echo. 
)

echo **** openvino-ai-plugins-gimp Setup started ****

REM Find the highest installed Python version below 3.15 (OpenVINO does not yet support 3.15+)
setlocal enabledelayedexpansion
set "PY_BEST_MINOR=-1"
set "PY_BEST_VER="
for /f "tokens=1" %%v in ('py -0p 2^>nul ^| findstr /r "^ *-V:3\."') do (
    set "PY_VER=%%v"
    set "PY_VER=!PY_VER:-V:=!"
    for /f "tokens=2 delims=." %%m in ("!PY_VER!") do (
        if %%m LSS 15 if %%m GTR !PY_BEST_MINOR! (
            set "PY_BEST_MINOR=%%m"
            set "PY_BEST_VER=!PY_VER!"
        )
    )
)
endlocal & set "PY_BEST_VER=%PY_BEST_VER%"
set "PY_CMD="
if defined PY_BEST_VER (
    set "PY_CMD=py -%PY_BEST_VER%"
) else (
    REM No py launcher (e.g. pyenv-win): use the python on PATH, if it is supported
    call :find_path_python
)
if not defined PY_CMD (
    echo No supported Python installation ^(below 3.15^) found via the py launcher or on PATH.
    echo Install Python 3.12 or 3.14 and ensure it is registered with the py launcher or on PATH.
    exit /b 1
)
echo Using Python %PY_BEST_VER% for the virtual environment.

REM Create a virtual environment
call %PY_CMD% -m venv gimpenv3 || (set "FAIL_MSG=Could not create the Python virtual environment gimpenv3" & goto fail)

if not exist "gimpenv3\Scripts\activate.bat" (set "FAIL_MSG=Could not find gimpenv3\Scripts\activate.bat" & goto fail)
call "gimpenv3\Scripts\activate"
set VENV_ACTIVE=1

REM Install required packages. constraints.txt pins every package to a tested version,
REM so a new release upstream cannot break a fresh install.
pip install -c "%~dp0constraints.txt" wmi || (set "FAIL_MSG=Could not install the wmi Python package" & goto fail)
REM torch and torchvision come first, alone, from the PyTorch CPU index, matching constraints.txt.
pip install -c "%~dp0constraints.txt" --index-url https://download.pytorch.org/whl/cpu --no-deps torch torchvision || (set "FAIL_MSG=Could not install the CPU build of PyTorch" & goto fail)
pip install -c "%~dp0constraints.txt" "%~dp0\." || (set "FAIL_MSG=Could not install the openvino-ai-plugins-gimp Python package" & goto fail)

REM post install steps:
python -c "from gimpopenvino import install_utils; install_utils.complete_install(repo_weights_dir=r'%script_dir%\weights')" || (set "FAIL_MSG=Post-installation setup failed" & goto fail)

echo **** openvino-ai-plugins-gimp Setup Ended ****
call deactivate
set VENV_ACTIVE=0
rem cls
echo.
REM copy to gimp plugin dir
REM robocopy exit codes 0-7 mean success, 8 and above mean at least one copy failed.
echo Installing plugin in "%PLUGIN_DIR%"
set COPY_FAILED=0
REM The old Semantic Segmentation plugin was replaced by Image Segmentation (sam_ov); remove a stale copy.
if exist "%PLUGIN_DIR%\semseg_ov" rmdir /s /q "%PLUGIN_DIR%\semseg_ov"
for /d %%d in (openvino_utils sam_ov stable_diffusion_ov superresolution_ov fastsd_ov ai_chat_ov ) do (
    robocopy "gimpenv3\Lib\site-packages\gimpopenvino\plugins\%%d" "%PLUGIN_DIR%\%%d" /mir /NFL /NDL /NJH /NJS /nc /ns /np
    if errorlevel 8 (
        echo ERROR: Could not copy the %%d plugin to "%PLUGIN_DIR%"
        set COPY_FAILED=1
    )
)
if %COPY_FAILED% EQU 1 (set "FAIL_MSG=Could not copy the plugins to %PLUGIN_DIR%" & goto fail)

echo *** openvino-ai-plugins-gimp Installed ***
echo.

if %MODEL_SETUP% EQU 1 (
    echo **** OpenVINO MODEL SETUP STARTED ****
    gimpenv3\Scripts\python.exe "%~dp0\model_setup.py" || (set "FAIL_MSG=Model setup failed" & goto fail)
)

REM return to the directory where we started.
cd /d "%current_dir%"
exit /b 0

REM Print FAIL_MSG, clean up and exit with an error.
:fail
echo ERROR: %FAIL_MSG%
echo **** openvino-ai-plugins-gimp installation FAILED ****
if %VENV_ACTIVE% EQU 1 call deactivate
cd /d "%current_dir%"
exit /b 1

REM Look for gimp-<major.minor>.exe in the default GIMP 3 install folders
REM (all users and current user) and for the Microsoft Store package,
REM and set GIMP_VERSION to the newest one found.
:detect_gimp_version
set "GIMP_VERSION="
for %%p in ("%ProgramFiles%\GIMP 3\bin" "%LOCALAPPDATA%\Programs\GIMP 3\bin") do (
    for %%f in ("%%~p\gimp-3.*.exe") do call :check_gimp_exe "%%~nf"
)
for /f "usebackq delims=" %%v in (`powershell -NoProfile -NonInteractive -Command "Get-AppxPackage -Name 'GIMP.*' | ForEach-Object { $v = [version]$_.Version; 'gimp-' + $v.Major + '.' + $v.Minor }" 2^>nul`) do call :check_gimp_exe "%%v"
goto :eof

REM Set PY_CMD and PY_BEST_VER from the python on PATH if it is Python 3 below 3.15.
REM "call" is needed because pyenv-win's python is a .bat shim.
:find_path_python
set "PY_PATH_VER="
for /f "tokens=2" %%v in ('call python --version 2^>nul') do set "PY_PATH_VER=%%v"
if not defined PY_PATH_VER goto :eof
for /f "tokens=1,2 delims=." %%a in ("%PY_PATH_VER%") do (
    if "%%a"=="3" if %%b LSS 15 (
        set "PY_CMD=python"
        set "PY_BEST_VER=%PY_PATH_VER%"
    )
)
goto :eof

:check_gimp_exe
set "gimp_exe_name=%~1"
set "gimp_exe_ver=%gimp_exe_name:~5%"
echo %gimp_exe_ver%| findstr /r "^3\.[0-9][0-9]*$" >nul || goto :eof
if not defined GIMP_VERSION (
    set "GIMP_VERSION=%gimp_exe_ver%"
    goto :eof
)
REM keep the higher minor version
set /a "new_minor=%gimp_exe_ver:~2%", "cur_minor=%GIMP_VERSION:~2%"
if %new_minor% GTR %cur_minor% set "GIMP_VERSION=%gimp_exe_ver%"
goto :eof
