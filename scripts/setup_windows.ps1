param(
    [switch]$Packaging
)

$ErrorActionPreference = "Stop"

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$venvPath = Join-Path $projectRoot ".venv"
$venvPython = Join-Path $venvPath "Scripts\python.exe"

# Create the virtual environment if it does not exist.
if (-not (Test-Path -LiteralPath $venvPython)) {
    $bootstrapPython = (Get-Command python -ErrorAction Stop).Source

    Write-Host "Creating virtual environment..." -ForegroundColor Cyan
    & $bootstrapPython -m venv $venvPath
}

& $venvPython -m pip install --upgrade pip

# Check whether the computer has an NVIDIA GPU.
$nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue

# Check whether this environment already has working CUDA PyTorch.
$cudaProbe = @(
    & $venvPython -c "import torch; print('1' if torch.cuda.is_available() and torch.version.cuda else '0')" 2>$null
)

$cudaReady = (
    $LASTEXITCODE -eq 0 -and
    $cudaProbe.Count -gt 0 -and
    $cudaProbe[-1].Trim() -eq "1"
)

if ($null -ne $nvidiaSmi -and -not $cudaReady) {
    Write-Host "NVIDIA GPU detected." -ForegroundColor Cyan
    Write-Host "Installing PyTorch 2.11 with CUDA 12.8..." -ForegroundColor Cyan

    & $venvPython -m pip install `
        --upgrade `
        --force-reinstall `
        "torch==2.11.0" `
        --index-url "https://download.pytorch.org/whl/cu128"
}
elseif ($null -eq $nvidiaSmi -and -not $cudaReady) {
    Write-Host "No NVIDIA GPU detected." -ForegroundColor Yellow
    Write-Host "Installing CPU PyTorch..." -ForegroundColor Yellow

    & $venvPython -m pip install `
        --upgrade `
        "torch==2.11.0" `
        --index-url "https://download.pytorch.org/whl/cpu"
}
else {
    Write-Host "CUDA-enabled PyTorch is already available." -ForegroundColor Green
}

# Install Kazi K3 and its optional dependencies.
$extras = if ($Packaging) {
    "desktop,dev,packaging"
}
else {
    "desktop,dev"
}

$editableTarget = "{0}[{1}]" -f $projectRoot, $extras

& $venvPython -m pip install -e $editableTarget

# Display the selected runtime.
& $venvPython -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU fallback')"

if ($LASTEXITCODE -ne 0) {
    throw "The PyTorch runtime check failed."
}

# Fail clearly if an NVIDIA GPU exists but CUDA still does not work.
if ($null -ne $nvidiaSmi) {
    & $venvPython -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)"

    if ($LASTEXITCODE -ne 0) {
        throw "An NVIDIA GPU was detected, but PyTorch could not initialize CUDA. Update the NVIDIA driver and run this script again."
    }
}

Write-Host "`nKazi K3 is ready." -ForegroundColor Green
Write-Host "Launch it with:"
Write-Host ".\.venv\Scripts\kazi-k3.exe"