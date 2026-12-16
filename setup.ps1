# Installs everything once:  powershell -ExecutionPolicy Bypass -File setup.ps1
# Needs Python 3.14 (python.org) and R 4.6 (cran.r-project.org). Safe to run again.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
. .\find_r.ps1
$rscript = Find-Rscript

if (-not (Test-Path '.venv\Scripts\python.exe')) {
    if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
        throw 'Python was not found. Install Python 3.14 from python.org, then run setup.ps1 again.'
    }
    Write-Host '[1/3] Creating the Python environment (.venv) ...'
    py -3.14 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.14 was not found. Install it from python.org.' }
}

Write-Host '[2/3] Installing the Python packages (a large download) ...'
.venv\Scripts\python.exe -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Installing the Python packages failed.' }

Write-Host '[3/3] Installing the R packages ...'
& $rscript R_pipeline/install_packages.R
if ($LASTEXITCODE -ne 0) { throw 'Installing the R packages failed.' }

Write-Host ''
Write-Host 'Ready. Start the application with:  powershell -ExecutionPolicy Bypass -File start.ps1'
