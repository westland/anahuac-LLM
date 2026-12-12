# Deploy merged GGUF into Ollama (0.34.1+) on Windows and run bilingual ES+EN market smoke tests
# Usage: .\create_ollama_model.ps1 -GgufPath "..\..\outputs\consumer-llm-qwen2.5-7b\gguf\unsloth.Q8_0.gguf" -ModelName "consumer-llm"
param(
    [Parameter(Mandatory=$true)]
    [string]$GgufPath,
    [string]$ModelName = "consumer-llm"
)

$ErrorActionPreference = "Stop"
$ResolvedGguf = (Resolve-Path $GgufPath).Path
$GgufDir = Split-Path -Parent $ResolvedGguf
$GgufFile = Split-Path -Leaf $ResolvedGguf
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

$Template = Get-Content (Join-Path $ScriptDir "Modelfile.consumer-llm.q8") -Raw -Encoding UTF8
$ModelfileOut = Join-Path $GgufDir "Modelfile.$ModelName"
$Updated = $Template -replace "(?m)^FROM .*$", "FROM ./$GgufFile"
[System.IO.File]::WriteAllText($ModelfileOut, $Updated, (New-Object System.Text.UTF8Encoding $false))

Write-Host "Creating Ollama model '$ModelName' from $ResolvedGguf ..." -ForegroundColor Cyan
Push-Location $GgufDir
try {
    ollama create $ModelName -f $ModelfileOut
} finally {
    Pop-Location
}

Write-Host "`n=== [ES Test] Agua y Energía (ENIGH 2024 + DENUE 2026 + pulse-mexico) ===" -ForegroundColor Yellow
ollama run $ModelName "Resume el mercado de suministro de agua (CCIF 0441) y electricidad residencial (CCIF 0451) en México combinando ENIGH 2024, DENUE 2026 y los dolores reales de pulse-mexico.com."

Write-Host "`n=== [EN Test] Mexico E-Commerce & Retail Channels ===" -ForegroundColor Yellow
ollama run $ModelName "Summarize Mexico e-commerce adoption and top barriers in ENDUTIH 2025 alongside ENIGH 2024 cash vs digital payment dynamics."

Write-Host "`n=== [ES/EN Fused Ideation Test] GIM Ch. 2 Feature Map + INEGI/pulse-mexico ===" -ForegroundColor Yellow
ollama run $ModelName "Aplica el Mapa de Atributos 3x3 y la sustracción de características (Capítulo 2 de Gestión Global de la Innovación) para diseñar un negocio que resuelva los dolores de suministro de agua (CCIF 0441) reportados en pulse-mexico.com y ENIGH 2024."

Write-Host "`nDone! Chat anytime with: ollama run $ModelName" -ForegroundColor Green
