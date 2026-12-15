param(
    [string]$BinDir = "",
    [string]$GuiExe = "",
    [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

if (-not $BinDir) {
    $RelBin = Join-Path $RepoRoot "build\rtx5080-win-release\bin"
    $DevBin = Join-Path $RepoRoot "build\rtx5080-win-dev\bin"
    if (Test-Path (Join-Path $RelBin "xinfer-swap.exe")) {
        $BinDir = $RelBin
    } elseif (Test-Path (Join-Path $DevBin "xinfer-swap.exe")) {
        $BinDir = $DevBin
    } else {
        throw "Could not find built Xinfer binaries in build\rtx5080-win-release\bin or build\rtx5080-win-dev\bin."
    }
}

if (-not $OutDir) {
    $OutDir = Join-Path $RepoRoot "dist\xinfer-win-x64"
}

if (Test-Path $OutDir) {
    Remove-Item -Recurse -Force $OutDir
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $OutDir "bin") | Out-Null

$ProductExes = @(
    "xinfer.exe",
    "xinfer-serve.exe",
    "xinfer-swap.exe",
    "xinfer-perplexity.exe",
    "xinfer-pack.exe"
)
foreach ($exe in $ProductExes) {
    $src = Join-Path $BinDir $exe
    if (Test-Path $src) {
        Copy-Item $src (Join-Path $OutDir "bin\$exe") -Force
    }
}

Get-ChildItem -Path $BinDir -Filter "*.dll" -File | ForEach-Object {
    Copy-Item $_.FullName (Join-Path $OutDir "bin\$($_.Name)") -Force
}

if (-not $GuiExe) {
    $CandidateGui = Join-Path $RepoRoot "desktop\src-tauri\target\release\xinfer-desktop.exe"
    if (Test-Path $CandidateGui) {
        $GuiExe = $CandidateGui
    }
}
if ($GuiExe -and (Test-Path $GuiExe)) {
    Copy-Item $GuiExe (Join-Path $OutDir "xinfer-desktop.exe") -Force
}

Copy-Item -Recurse -Force (Join-Path $RepoRoot "tools") (Join-Path $OutDir "tools")
Get-ChildItem -Path (Join-Path $OutDir "tools") -Directory -Recurse -Filter "__pycache__" | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
Get-ChildItem -Path (Join-Path $OutDir "tools") -Directory -Recurse -Filter ".pytest_cache" | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
Get-ChildItem -Path (Join-Path $OutDir "tools\xinfer_agent") -Directory -Filter "tests" | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path (Join-Path $OutDir "examples\configs") | Out-Null
Copy-Item (Join-Path $RepoRoot "examples\configs\*") (Join-Path $OutDir "examples\configs") -Force
Copy-Item (Join-Path $RepoRoot "README.md") (Join-Path $OutDir "README.md") -Force
if (Test-Path (Join-Path $RepoRoot "LICENSE")) {
    Copy-Item (Join-Path $RepoRoot "LICENSE") (Join-Path $OutDir "LICENSE") -Force
}
if (Test-Path (Join-Path $RepoRoot "NOTICE")) {
    Copy-Item (Join-Path $RepoRoot "NOTICE") (Join-Path $OutDir "NOTICE") -Force
}

Write-Host "Staged Xinfer release folder at $OutDir"
