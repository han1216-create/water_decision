@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 清流智检 - YOLO26s Web系统
set "PY=D:\yolo_env\Scripts\python.exe"
if not exist "%PY%" (
    echo 未找到 D:\yolo_env\Scripts\python.exe
    echo 请在本文件中修改 PY 为你的 Python 解释器路径。
    pause
    exit /b 1
)
"%PY%" -c "import flask, ultralytics, PIL, torch" 2>nul
if errorlevel 1 (
    echo 缺少依赖。请打开 PyCharm 终端执行以下命令，再重新双击启动网站.bat：
    echo D:\yolo_env\Scripts\python.exe -m pip install flask
    pause
    exit /b 1
)
if not exist "models\best.pt" (
    echo 未找到 models\best.pt，请检查模型文件是否完整。
    pause
    exit /b 1
)
echo 正在启动本机网页系统...
echo 地址：http://127.0.0.1:5000
echo 请保持这个黑色窗口开启。按 Ctrl+C 可结束网站。
start "" cmd /c "timeout /t 3 >nul & start http://127.0.0.1:5000"
"%PY%" app.py
pause
