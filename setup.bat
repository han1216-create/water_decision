@echo off
cd /d "%~dp0"
set "PY=D:\yolo_env\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 (echo Installation failed. Check network and Python environment.& pause & exit /b 1)
if not exist .env copy .env.example .env >nul
"%PY%" -c "import torch,ultralytics,flask,cv2; print('CUDA:',torch.cuda.is_available()); print('Ultralytics:',ultralytics.__version__)"
pause
