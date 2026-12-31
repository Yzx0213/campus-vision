# Zero-C-drive environment setup relative to repository root
# Usage: . .\scripts\env_f_drive.ps1

$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$CacheRoot = Join-Path $ProjectRoot ".cache"

$env:PROJECT_ROOT = $ProjectRoot
$env:UV_CACHE_DIR = Join-Path $CacheRoot "uv"
$env:UV_PYTHON_INSTALL_DIR = Join-Path $CacheRoot "uv_python"
$env:PIP_CACHE_DIR = Join-Path $CacheRoot "pip"
$env:TORCH_HOME = Join-Path $CacheRoot "torch"
$env:HF_HOME = Join-Path $CacheRoot "huggingface"
$env:HUGGINGFACE_HUB_CACHE = Join-Path $CacheRoot "huggingface\hub"
$env:YOLO_CONFIG_DIR = Join-Path $CacheRoot "ultralytics"
$env:MPLCONFIGDIR = Join-Path $CacheRoot "matplotlib"
$env:TMP = Join-Path $CacheRoot "tmp"
$env:TEMP = Join-Path $CacheRoot "tmp"

$cacheDirs = @(
    $env:UV_CACHE_DIR,
    $env:UV_PYTHON_INSTALL_DIR,
    $env:PIP_CACHE_DIR,
    $env:TORCH_HOME,
    $env:HF_HOME,
    $env:HUGGINGFACE_HUB_CACHE,
    $env:YOLO_CONFIG_DIR,
    $env:MPLCONFIGDIR,
    $env:TMP
)

foreach ($dir in $cacheDirs) {
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
    }
}

$activateScript = Join-Path $env:PROJECT_ROOT ".venv\Scripts\Activate.ps1"
if (Test-Path $activateScript) {
    . $activateScript
}

Write-Host "[env_f_drive] Configured all caches/temp under $CacheRoot" -ForegroundColor Green
Write-Host "[env_f_drive] PROJECT_ROOT=$($env:PROJECT_ROOT)"
