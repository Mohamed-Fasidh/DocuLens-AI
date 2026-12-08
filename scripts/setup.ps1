$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
if ($Root -notlike 'E:\*') { throw 'Extract the project to E: first.' }
Set-Location $Root
$env:HF_HOME = Join-Path $Root '.cache\huggingface'
$env:PIP_CACHE_DIR = Join-Path $Root '.cache\pip'
$env:TEMP = Join-Path $Root '.cache\temp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
py -3.11 -m venv .venv
if ($LASTEXITCODE) { throw 'Python setup failed' }
$Python = '.\.venv\Scripts\python.exe'
& $Python -m pip install -r requirements.txt
if ($LASTEXITCODE) { throw 'Dependency installation failed' }
if (!(Test-Path .env)) { Copy-Item .env.example .env }
& $Python -m pytest -q
if ($LASTEXITCODE) { throw 'Tests failed' }
Write-Host 'Configure .env before running scripts\run.ps1'
