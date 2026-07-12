@echo off
echo ==============================================
echo Running Object Detection Script...
echo ==============================================
.venv\Scripts\python.exe run_detection.py
echo.
echo ==============================================
echo Completed! Annotated images are saved in the 'output_images' folder.
echo ==============================================
pause
