@echo off
chcp 65001 >nul
title MiniMax-H3 Dual-G4 Slot-A Supervisor (FL2VA Primary · 20h Blue-Green)
cd /d "%~dp0.."
if "%PORTAL_URL%"=="" set "PORTAL_URL=https://minimaxh3.battlesc2.top"
echo Starting MiniMax-H3 Slot-A Blue-Green Rolling Supervisor (20h auto-rotation)...
echo Permanent Portal: %PORTAL_URL%
python -u "studio\supervisor_10day.py" ^
  --slot-name slot-a --preload-family fl2va ^
  --days 10 --rotate-hours 20 --mode full --quant fp8 --gpu g4 --retry-rounds 30 --model-source hf --mount-drive ^
  --portal-url "%PORTAL_URL%" --attach-existing %*
pause
