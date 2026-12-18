@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 培养皿正圆裁切 - 批量处理

if "%~1"=="" (set "TARGET=D:\1\AI训练-克隆截图") else (set "TARGET=%~1")

echo.
echo   ============================================
echo    培养皿正圆裁切 - 批量处理
echo    目标: %TARGET%
echo   ============================================
echo.
echo   （也可以把整个文件夹拖到本文件上再松手）
echo.

python batch.py "%TARGET%"

echo.
echo   处理完成。报告在目标目录下的 cropped_circle 里，
echo   双击 report.html 即可用浏览器查看。
echo.
pause
