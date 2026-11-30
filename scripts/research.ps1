param(
    [ValidateSet('run','prepare','encode','train','evaluate','measure','dynamic','report')]
    [string]$Stage = 'run'
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$env:PYTHONIOENCODING = 'utf-8'
$env:TEMP = Join-Path $projectRoot '.tmp'
$env:TMP = $env:TEMP
$env:MPLCONFIGDIR = Join-Path $projectRoot '.cache\matplotlib'
$env:PIP_CACHE_DIR = Join-Path $projectRoot '.cache\pip'
& .venv\Scripts\python.exe -u -m flyindex research $Stage
if ($LASTEXITCODE -ne 0) { throw 'Research stage failed; inspect the output above' }
