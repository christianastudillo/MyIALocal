# Instala Ollama y descarga los modelos recomendados para 8 GB de VRAM (RTX 5060)
$ErrorActionPreference = "Stop"

function Resolve-OllamaExe {
    $cmd = Get-Command ollama -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }

    $candidates = @(
        "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe",
        "$env:ProgramFiles\Ollama\ollama.exe"
    )
    foreach ($path in $candidates) {
        if (Test-Path $path) {
            $dir = Split-Path $path -Parent
            if ($env:Path -notlike "*$dir*") {
                $env:Path = "$dir;$env:Path"
            }
            return $path
        }
    }
    return $null
}

$ollamaExe = Resolve-OllamaExe
if (-not $ollamaExe) {
    Write-Host "Instalando Ollama con winget..." -ForegroundColor Cyan
    winget install --id Ollama.Ollama -e --accept-package-agreements --accept-source-agreements
    $ollamaExe = Resolve-OllamaExe
} else {
    Write-Host "Ollama ya esta instalado en: $ollamaExe" -ForegroundColor Green
}

if (-not $ollamaExe) {
    throw "Ollama se instalo, pero no se encontro ollama.exe. Cierra y abre PowerShell de nuevo e intenta otra vez."
}

# Asegura que el servicio local de Ollama este escuchando en 127.0.0.1:11434
try {
    Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 2 | Out-Null
} catch {
    Write-Host "Iniciando servicio de Ollama en segundo plano..." -ForegroundColor Cyan
    Start-Process -FilePath $ollamaExe -ArgumentList "serve" -WindowStyle Hidden
    Start-Sleep -Seconds 3
}

Write-Host "Descargando modelo conversacional qwen2.5:7b (~4.7 GB)..." -ForegroundColor Cyan
& $ollamaExe pull qwen2.5:7b

Write-Host "Descargando modelo de embeddings nomic-embed-text (~274 MB)..." -ForegroundColor Cyan
& $ollamaExe pull nomic-embed-text

Write-Host "Listo. Ollama esta configurado para Mi IA Local." -ForegroundColor Green
