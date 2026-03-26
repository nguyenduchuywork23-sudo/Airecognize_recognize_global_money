param(
    [string]$PythonExe = "python"
)

$ErrorActionPreference = "Stop"

$version = & $PythonExe -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"

if ($LASTEXITCODE -ne 0) {
    throw "Unable to query Python version from $PythonExe"
}

if ($version -notin @("3.9", "3.10", "3.11", "3.12")) {
    Write-Warning "Detected Python $version. On Windows this setup is likely CPU-only for PyTorch."
    Write-Warning "For GPU training, install Python 3.12 and use scripts/setup_env_gpu.ps1."
}

& $PythonExe -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

Write-Host "Environment ready in .venv"
