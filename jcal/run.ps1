$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$python = Join-Path (Get-Location) '.venv_jcal/Scripts/python.exe'
foreach ($task in 'kdd_audit', 'e09', 'active_pilot', 'oulad', 'summary') {
    Write-Host "Running jcal.$task"
    & $python -u -m "jcal.$task"
    if ($LASTEXITCODE -ne 0) {
        throw "jcal.$task exited with code $LASTEXITCODE"
    }
}
