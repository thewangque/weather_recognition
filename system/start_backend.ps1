param([int]$Port = 8000)
$ErrorActionPreference = 'Stop'
$backendDir = Join-Path $PSScriptRoot 'backend'
$backendPython = if ($env:RADAR_PYTHON) {
    $env:RADAR_PYTHON
} else {
    (Get-Command python -CommandType Application -ErrorAction SilentlyContinue).Source
}
if (-not $backendPython -or -not (Test-Path -LiteralPath $backendPython -PathType Leaf)) {
    throw 'Activate the model Python environment or set RADAR_PYTHON to its python.exe path.'
}
Push-Location $backendDir
try {
    & $backendPython manage.py runserver "127.0.0.1:$Port"
    if ($LASTEXITCODE -ne 0) { throw 'Django exited with an error.' }
} finally {
    Pop-Location
}
