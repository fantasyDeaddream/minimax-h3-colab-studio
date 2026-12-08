@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
cd /d "%~dp0.."
echo Stopping MiniMax-H3 Dual-G4 Supervisors and releasing Colab sessions...
for %%F in ("studio\logs\supervisor_10day.pid" "studio\logs\supervisor_slot-b.pid") do (
  if exist %%F (
    set /p SUP_PID=<%%F
    taskkill /PID !SUP_PID! /T /F 2>nul
  )
)
colab stop -s h3-studio-blue 2>nul
colab stop -s h3-studio-green 2>nul
colab stop -s h3-slotb-blue 2>nul
colab stop -s h3-slotb-green 2>nul
colab sessions
colab usage
pause
