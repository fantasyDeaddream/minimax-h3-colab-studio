@echo off
chcp 65001 >nul
title MiniMax-H3 Dual-G4 Slot-B Supervisor (Ref2VA Primary + Auto-Rebalance)
cd /d "%~dp0.."
if "%PORTAL_URL%"=="" set "PORTAL_URL=https://minimaxh3.battlesc2.top"
python -u "studio\supervisor_10day.py" ^
  --slot-name slot-b ^
  --preload-family ref2va ^
  --auto-rebalance-from-slot slot-a ^
  --rebalance-family ref2va ^
  --days 10 ^
  --rotate-hours 20 ^
  --mode full ^
  --quant fp8 ^
  --gpu g4 ^
  --retry-rounds 30 ^
  --model-source hf ^
  --mount-drive ^
  --portal-url "%PORTAL_URL%" ^
  --attach-existing %*
