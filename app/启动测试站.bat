@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 培养皿去壁裁切 - 本地测试站

echo.
echo   ============================================
echo    培养皿去壁裁切 - 本地测试站
echo    地址: http://127.0.0.1:8000
echo    关闭此窗口即停止服务
echo   ============================================
echo.

rem ---- 若服务已在运行，直接开浏览器即可 ----
netstat -ano | findstr /r /c:"127.0.0.1:8000 .*LISTENING" >nul 2>&1
if not errorlevel 1 (
    echo   [i] 服务已在运行，直接打开页面。
    start "" http://127.0.0.1:8000
    timeout /t 3 >nul
    exit /b 0
)

start "" http://127.0.0.1:8000

rem ---- 崩溃自动重启 ----
:loop
python server.py
if errorlevel 1 (
    echo.
    echo   [!] 服务异常退出，3 秒后自动重启（按 Ctrl+C 可中止）
    timeout /t 3 >nul
    goto loop
)

echo.
echo   服务已停止。
pause
