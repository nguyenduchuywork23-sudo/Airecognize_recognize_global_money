param(
    [Parameter(Mandatory = $true)]
    [string]$PythonExe
)

$ErrorActionPreference = "Stop"

$version = & $PythonExe -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"

if ($LASTEXITCODE -ne 0) {
    throw "Unable to query Python version from $PythonExe"
}

if ($version -notin @("3.9", "3.10", "3.11", "3.12")) {
    throw "PyTorch GPU on Windows should use Python 3.9-3.12. Detected: $version"
}

& $PythonExe -m venv .venv-gpu
.\.venv-gpu\Scripts\python.exe -m pip install --upgrade pip
.\.venv-gpu\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv-gpu\Scripts\python.exe -m pip install -r requirements.txt

Write-Host "GPU-oriented environment ready in .venv-gpu"
