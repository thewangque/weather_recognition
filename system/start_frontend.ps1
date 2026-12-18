$ErrorActionPreference = 'Stop'
$runtimeDir = Join-Path $env:USERPROFILE '.cache\codex-runtimes\codex-primary-runtime\dependencies'
$nodeCommand = Get-Command node -ErrorAction SilentlyContinue
if (-not $nodeCommand) {
    $runtimeNode = Join-Path $runtimeDir 'node\bin\node.exe'
    if (-not (Test-Path -LiteralPath $runtimeNode)) {
        throw 'Node.js is missing. Install a supported Node.js LTS release.'
    }
    $env:PATH = (Split-Path $runtimeNode) + ';' + $env:PATH
}
$pnpmCommand = Get-Command pnpm.cmd -ErrorAction SilentlyContinue
if ($pnpmCommand) {
    $packageManager = $pnpmCommand.Source
} else {
    $packageManager = Join-Path $runtimeDir 'bin\fallback\pnpm.cmd'
    if (-not (Test-Path -LiteralPath $packageManager)) {
        throw 'pnpm is missing. Install pnpm and run pnpm install in system/frontend.'
    }
}
$frontendDir = Join-Path $PSScriptRoot 'frontend'
if (-not (Test-Path -LiteralPath (Join-Path $frontendDir 'node_modules'))) {
    throw 'Frontend dependencies are missing. Run pnpm install in system/frontend.'
}
Push-Location $frontendDir
try {
    & $packageManager dev
    if ($LASTEXITCODE -ne 0) { throw 'Vite exited with an error.' }
} finally {
    Pop-Location
}
