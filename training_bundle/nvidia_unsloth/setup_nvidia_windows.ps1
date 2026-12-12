# One-command setup for Windows NVIDIA GPU machines (e.g., westland-ultra9 or RTX workstation)
# Run in PowerShell 5.1+ from c:\Users\chris\Desktop\innovation_LLMs\training_bundle\nvidia_unsloth
$ErrorActionPreference = "Stop"

Write-Host "=== 1. Verifying NVIDIA GPU ===" -ForegroundColor Cyan
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvDir = Join-Path $ScriptDir ".venv_unsloth"

Write-Host "=== 2. Creating Python 3.12 virtual environment ===" -ForegroundColor Cyan
if (Get-Command uv -ErrorAction SilentlyContinue) {
    uv venv --python 3.12 $VenvDir
} else {
    py -3.12 -m venv $VenvDir
}

$Py = Join-Path $VenvDir "Scripts\python.exe"
$Pip = Join-Path $VenvDir "Scripts\pip.exe"

& $Py -m pip install --upgrade pip
Write-Host "=== 3. Installing PyTorch CUDA 12.4 + Unsloth + triton-windows ===" -ForegroundColor Cyan
& $Pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
& $Pip install triton-windows
& $Pip install -r (Join-Path $ScriptDir "requirements_unsloth.txt")

Write-Host "`nSetup complete! Train gim-llm with:" -ForegroundColor Green
Write-Host "  & `"$Py`" `"$ScriptDir\train_gim_llm_unsloth.py`" ``"
Write-Host "      --train-file `"$ScriptDir\..\..\dataset\gim_llm_train_messages.jsonl`" ``"
Write-Host "      --val-file `"$ScriptDir\..\..\dataset\gim_llm_val_messages.jsonl`" ``"
Write-Host "      --output-dir `"$ScriptDir\..\..\outputs\gim-llm-qwen2.5-7b`" ``"
Write-Host "      --epochs 3 --batch-size 2 --grad-accum 8 --export-q4"
