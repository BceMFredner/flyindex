$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$env:PYTHONIOENCODING = 'utf-8'
$env:TEMP = Join-Path $projectRoot '.tmp'
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = Join-Path $projectRoot '.cache\pip'
$env:MPLCONFIGDIR = Join-Path $projectRoot '.cache\matplotlib'
& .venv\Scripts\python.exe -u -m flyindex run
if ($LASTEXITCODE -ne 0) { throw 'Experiment failed; check the output above' }
