# Starts the dashboard:  powershell -ExecutionPolicy Bypass -File start.ps1
#   -Network     other devices in the network may open it too (read "Deployment" in README.md first)
#   -Port 8080   another port (default 7788)
param([switch]$Network, [int]$Port = 7788)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
. .\find_r.ps1
if (-not (Test-Path '.venv\Scripts\python.exe')) { throw 'Not installed yet. Run setup.ps1 first.' }
$env:DMS_PORT = $Port
$env:DMS_HOST = if ($Network) { '0.0.0.0' } else { '127.0.0.1' }
Write-Host "Dashboard: http://127.0.0.1:$Port   (stop it with Ctrl+C)"
& (Find-Rscript) R_pipeline/run_dashboard.R
