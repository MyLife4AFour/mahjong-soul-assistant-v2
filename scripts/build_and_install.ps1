param(
    [string]$TargetDir = 'E:\deepseekharness\MahjongSoulAssistantV2',
    [switch]$SkipTests
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$python = Join-Path $root '.venv\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw "Python environment not found: $python"
}

if (-not $SkipTests) {
    $env:PYTHONPATH = 'src'
    & $python -X utf8 -m pytest -q
    if ($LASTEXITCODE -ne 0) { throw "pytest failed with exit code $LASTEXITCODE" }
}

$previousErrorAction = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
& $python -m PyInstaller --noconfirm --clean MahjongSoulAssistantV2.spec *> (Join-Path $root 'build.log')
$buildExitCode = $LASTEXITCODE
$ErrorActionPreference = $previousErrorAction
if ($buildExitCode -ne 0) {
    Get-Content (Join-Path $root 'build.log') -Tail 40
    throw "PyInstaller failed with exit code $buildExitCode"
}

$distDir = Join-Path $root 'dist\MahjongSoulAssistantV2'
if (-not (Test-Path -LiteralPath (Join-Path $distDir 'MahjongSoulAssistantV2.exe'))) {
    throw "Built executable missing under $distDir"
}

# Robocopy exit codes 0-7 are success; 8+ are failures.
robocopy $distDir $TargetDir /MIR /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { throw "robocopy failed with exit code $LASTEXITCODE" }

$installedExe = Join-Path $TargetDir 'MahjongSoulAssistantV2.exe'
if (-not (Test-Path -LiteralPath $installedExe)) { throw "Installed executable missing: $installedExe" }
Write-Host "Build complete and installed: $installedExe"
exit 0
