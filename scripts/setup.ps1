$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$env:TEMP = Join-Path $projectRoot '.tmp'
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = Join-Path $projectRoot '.cache\pip'
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
python scripts/bootstrap.py
if ($LASTEXITCODE -ne 0) { throw 'Bootstrap failed' }
& .venv\Scripts\python.exe -m flyindex doctor
if ($LASTEXITCODE -ne 0) { throw 'Installation verification failed' }
