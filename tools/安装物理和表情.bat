@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo [错误] 未检测到 Python，请先安装 Python 3.11 或更高版本并勾选 Add Python to PATH。
    pause
    exit /b 1
)

python -B -X utf8 "%~dp0install_skin_pose.py" %*
echo.
pause
