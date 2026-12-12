# Deploy merged GGUF into Ollama (0.34.1+) on Windows and run bilingual EN+ES smoke tests
# Usage: .\create_ollama_model.ps1 -GgufPath "..\..\outputs\gim-llm-qwen2.5-7b\gguf\unsloth.Q8_0.gguf" -ModelName "gim-llm"
param(
    [Parameter(Mandatory=$true)]
    [string]$GgufPath,
    [string]$ModelName = "gim-llm"
)

$ErrorActionPreference = "Stop"
$ResolvedGguf = (Resolve-Path $GgufPath).Path
$GgufDir = Split-Path -Parent $ResolvedGguf
$GgufFile = Split-Path -Leaf $ResolvedGguf
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

$TemplatePath = Join-Path $ScriptDir "Modelfile.gim-llm.q8"
$ModelfileOut = Join-Path $GgufDir "Modelfile.$ModelName"

$Template = Get-Content $TemplatePath -Raw -Encoding UTF8
$Updated = $Template -replace "(?m)^FROM .*$", "FROM ./$GgufFile"
[System.IO.File]::WriteAllText($ModelfileOut, $Updated, (New-Object System.Text.UTF8Encoding $false))

Write-Host "Creating Ollama model '$ModelName' from $ResolvedGguf ..." -ForegroundColor Cyan
Push-Location $GgufDir
try {
    ollama create $ModelName -f $ModelfileOut
} finally {
    Pop-Location
}

Write-Host "`n=== Running Bilingual Verification Smoke Tests ===" -ForegroundColor Green
Write-Host "`n[EN Test] Five-Stage Innovation Workflow:" -ForegroundColor Yellow
ollama run $ModelName "Summarize Westland's Five-Stage Innovation Workflow and how it replaces the Business Model Canvas in 5 bullet points."

Write-Host "`n[ES Test] Tokenómica de la IA y Empresa Agéntica:" -ForegroundColor Yellow
ollama run $ModelName "En 5 puntos concisos, explica la tokenómica de la IA y el modelo circular de empresa agéntica del Capítulo 14."

Write-Host "`nDone! Chat anytime with: ollama run $ModelName" -ForegroundColor Green
