@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo 未找到项目环境，请先按 README.md 安装客户端。
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -c "import sport_vision; from PySide6 import QtCore" >nul 2>&1
if errorlevel 1 (
    echo 客户端依赖尚未安装，请在项目目录执行：
    echo .venv\Scripts\python.exe -m pip install -e ".[desktop,dev]"
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m sport_vision %*
if errorlevel 1 (
    echo 客户端启动或运行失败，请查看上方提示。
    pause
    exit /b 1
)
