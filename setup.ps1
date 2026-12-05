# Tek komutla kurulum (Windows):  powershell -ExecutionPolicy Bypass -File setup.ps1
# Python ortamı, PyTorch (NVIDIA varsa CUDA), bağımlılıklar, SAM 2, model dosyaları, UV atlası ve
# arayüz derlemesi. Tekrar çalıştırmak güvenlidir: hazır olan adımlar hızlı geçer.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Invoke-Step {
    param([string]$Title, [scriptblock]$Block)
    Write-Host "`n== $Title" -ForegroundColor Cyan
    & $Block
    if ($LASTEXITCODE -ne 0) { Write-Host "HATA: '$Title' başarısız (çıkış kodu $LASTEXITCODE)" -ForegroundColor Red; exit 1 }
}

$hasUv = [bool](Get-Command uv -ErrorAction SilentlyContinue)
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $py)) {
    Invoke-Step "Python 3.12 ortamı (.venv)" {
        if ($hasUv) { uv venv --python 3.12 .venv } else { py -3.12 -m venv .venv }
    }
}

function Install-Pip {
    param([string[]]$PipArgs)
    if ($hasUv) { uv pip install --python $py @PipArgs } else { & $py -m pip install @PipArgs }
}
if (-not $hasUv) { Invoke-Step "pip güncelle" { & $py -m pip install --upgrade pip } }

$gpu = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
Invoke-Step ("PyTorch (" + $(if ($gpu) { "CUDA 12.4" } else { "CPU" }) + ")") {
    if ($gpu) { Install-Pip @("torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cu124") }
    else { Install-Pip @("torch", "torchvision") }
}
Invoke-Step "Bağımlılıklar (requirements.txt)" { Install-Pip @("-r", "requirements.txt") }
Invoke-Step "SAM 2" {
    $env:SAM2_BUILD_CUDA = "0"
    Install-Pip @("--no-deps", "git+https://github.com/facebookresearch/sam2.git")
}
Invoke-Step "Model dosyaları ve UV atlası (Pixel3DMM dahil ~4 GB, ilk kurulumda uzun sürer)" { & $py scripts\download_models.py }

if (Get-Command npm -ErrorAction SilentlyContinue) {
    Push-Location frontend
    try {
        Invoke-Step "Arayüz bağımlılıkları" { npm install }
        Invoke-Step "Arayüz derlemesi" { npm run build }
    } finally { Pop-Location }
} else {
    Write-Host "`nUYARI: Node.js bulunamadı, arayüz derlenmedi (https://nodejs.org, 20+)." -ForegroundColor Yellow
}

Write-Host "`nKurulum tamam. Çalıştırmak için:" -ForegroundColor Green
Write-Host "  .venv\Scripts\python -m uvicorn backend.server:app --host 127.0.0.1 --port 8000"
Write-Host "  tarayıcı: http://localhost:8000"
