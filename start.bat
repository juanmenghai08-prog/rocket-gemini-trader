@echo off
chcp 65001 >nul
title Project Rocket-Meow
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "PY_EXE="
set "PY_ARGS="

for /f "delims=" %%I in ('where python 2^>nul') do (
    echo %%I | findstr /i "WindowsApps" >nul
    if errorlevel 1 (
        if not defined PY_EXE (
            "%%I" -c "import sys" >nul 2>&1 && set "PY_EXE=%%I"
        )
    )
)

if not defined PY_EXE (
    py -3 -c "import sys" >nul 2>&1 && (
        set "PY_EXE=py"
        set "PY_ARGS=-3"
    )
)

if not defined PY_EXE (
    for %%P in (
        "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
        "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
        "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
        "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
    ) do (
        if not defined PY_EXE if exist "%%~P" set "PY_EXE=%%~P"
    )
)

if not defined PY_EXE (
    echo [ERROR] Python 3.10+ not found. Please install Python 3.10 - 3.13 first.
    echo Download: https://www.python.org/downloads/
    pause >nul
    exit /b 1
)

"%PY_EXE%" %PY_ARGS% -c "import importlib.util as u, sys; sys.exit(0 if all(u.find_spec(m) for m in ('yaml','requests','openai','apscheduler','lark_oapi','akshare')) else 1)" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installing dependencies from requirements.txt ...
    "%PY_EXE%" %PY_ARGS% -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [WARN] Default PyPI failed, retrying with Aliyun mirror...
        "%PY_EXE%" %PY_ARGS% -m pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/
    )
)

"%PY_EXE%" %PY_ARGS% -u main.py --interactive-start %*

echo.
echo [Rocket-Meow stopped. Press any key to close...]
pause >nul
