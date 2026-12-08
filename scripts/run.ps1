$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:HF_HOME = Join-Path $PWD '.cache\huggingface'
& .\.venv\Scripts\python.exe -m streamlit run app.py
