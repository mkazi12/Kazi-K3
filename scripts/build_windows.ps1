$ErrorActionPreference = "Stop"

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$venvPython = Join-Path $projectRoot ".venv\Scripts\python.exe"

Push-Location $projectRoot
try {
    & $venvPython -m pip install ".[desktop,packaging]"

    & $venvPython -m PyInstaller `
        --noconfirm `
        --clean `
        --windowed `
        --onedir `
        --name "Kazi K3" `
        --icon "assets\kazi-k3.ico" `
        --add-data "web;llms_from_scratch/web" `
        --add-data "examples;llms_from_scratch/examples" `
        --collect-all webview `
        scripts\desktop_entry.py

    if ($LASTEXITCODE -ne 0) {
        throw "The Kazi K3 build failed."
    }
}
finally {
    Pop-Location
}

Write-Host "Desktop build created in dist\Kazi K3" -ForegroundColor Green