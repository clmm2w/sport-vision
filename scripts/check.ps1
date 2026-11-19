param([switch]$SkipLint)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "未找到项目虚拟环境，请先按 docs/development.md 安装开发依赖。"
}

Push-Location -LiteralPath $repoRoot
try {
    & $python -X utf8 -m unittest discover -s tests -t .
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    if (-not $SkipLint) {
        & $python -m ruff check .
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & $python -m ruff format --check .
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    & $python -m compileall -q src tests
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Host "检查完成。"
}
finally {
    Pop-Location
}
