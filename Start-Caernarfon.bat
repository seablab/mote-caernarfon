@echo off
setlocal EnableExtensions
title Caernarfon & Segontium 4-Era GIS Twin
cd /d "%~dp0"

echo.
echo ========================================================================
echo   Caernarfon ^& Segontium - 4-Era GIS Temporal Twin (No API Key Needed)
echo ========================================================================
echo.

where node >nul 2>&1
if errorlevel 1 (
    echo [!] Node.js is not installed on this PC yet.
    echo.
    echo     1. Download and install Node.js 24 LTS from: https://nodejs.org/
    echo     2. Click through the installer with default options.
    echo     3. Double-click Start-Caernarfon.bat again.
    echo.
    choice /C YN /M "Open https://nodejs.org/ in your browser now?"
    if not errorlevel 2 start "" "https://nodejs.org/"
    pause
    exit /b 1
)

for /f "delims=" %%v in ('node -v') do set "NODE_VER=%%v"
echo [OK] Found Node.js %NODE_VER%

node -e "const maj=parseInt(process.versions.node.split('.')[0],10); if(maj<24){ console.error('\n[!] This demo requires Node.js 24+ (found '+process.version+').\n    Please install Node.js 24 LTS from https://nodejs.org/ and re-run Start-Caernarfon.bat.\n'); process.exit(1); }"
if errorlevel 1 (
    pause
    exit /b 1
)

if not exist "node_modules" (
    echo.
    echo [1/3] First-time setup: installing packages...
    call npm install
    if errorlevel 1 (
        echo.
        echo [!] npm install failed. Check your internet connection and try again.
        pause
        exit /b 1
    )
)

if not exist ".tornus-cache\assets\polyhaven" (
    echo.
    echo [2/3] First-time setup: downloading ~65 MB of free CC0 Poly Haven textures ^& 3D models...
    call npm run sync-assets
    if errorlevel 1 (
        echo.
        echo [!] Asset sync failed. Check your internet connection and try again.
        pause
        exit /b 1
    )
)

echo.
echo [3/3] Starting Caernarfon ^& Segontium on http://localhost:5200/?height=720 ...
echo       Opening your browser automatically once the server is ready.
echo       Note: Requires desktop Google Chrome 157+ or Microsoft Edge 157+ (WebGPU).
echo       Keep this window open while exploring ^(close it or press Ctrl+C to stop^).
echo.

start "" /b node -e "const http=require('http'),cp=require('child_process'); const t0=Date.now(); function poll(){ if(Date.now()-t0>45000) process.exit(0); http.get('http://127.0.0.1:5200',r=>{ r.resume(); cp.spawn('cmd',['/c','start','','http://localhost:5200/?height=720'],{stdio:'ignore',detached:true}).unref(); process.exit(0); }).on('error',()=>setTimeout(poll,600)); } setTimeout(poll,900);"

call npm run dev
if errorlevel 1 (
    echo.
    echo [!] Viewer stopped with an error. See the message above.
    pause
)
endlocal
