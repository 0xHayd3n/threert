param(
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$NativeRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$AssetsPkgDir = Join-Path $NativeRoot "pkgs\threert_assets"
$CabiPkgDir   = Join-Path $NativeRoot "pkgs\threert_assets_cabi"
$LibDir       = Join-Path $AssetsPkgDir "lib"
$OutDll       = Join-Path $LibDir "threert_assets_native.dll"
$OutLib       = Join-Path $LibDir "threert_assets_native.lib"
$OutHdr       = Join-Path $LibDir "threert_assets_native.h"

if (-not $Force -and (Test-Path $OutDll) -and (Test-Path $OutLib) -and (Test-Path $OutHdr)) {
    $libTime = (Get-Item $OutDll).LastWriteTimeUtc
    $newestSrc = Get-ChildItem -Path @($AssetsPkgDir, $CabiPkgDir) -Filter "*.blood" -File |
        Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
    if ($newestSrc -and $newestSrc.LastWriteTimeUtc -le $libTime) {
        Write-Host "==> threert_assets_native.dll up-to-date ($([math]::Round((Get-Item $OutDll).Length / 1KB, 1)) KB)"
        exit 0
    }
}

$ProgFiles    = $env:ProgramFiles
$ProgFilesX86 = ${env:ProgramFiles(x86)}

$BloodBin = $null
foreach ($c in @("$env:USERPROFILE\.blood\bin", (Join-Path $ProgFiles "Blood\bin"))) {
    if (Test-Path (Join-Path $c "blood.exe")) { $BloodBin = $c; break }
}
if (-not $BloodBin) { throw "blood.exe not found." }

$LlvmBin = $null
foreach ($c in @("$env:USERPROFILE\.llvm\bin", (Join-Path $ProgFiles "LLVM\bin"))) {
    if (Test-Path (Join-Path $c "clang.exe")) { $LlvmBin = $c; break }
}
if (-not $LlvmBin) { throw "Windows LLVM (clang.exe) not found." }

$vsRoot = Join-Path $ProgFiles "Microsoft Visual Studio\2022\Community\VC\Tools\MSVC"
if (-not (Test-Path $vsRoot)) { $vsRoot = Join-Path $ProgFilesX86 "Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC" }
$msvcDir = Get-ChildItem $vsRoot -Directory | Sort-Object Name -Descending | Select-Object -First 1
if (-not $msvcDir) { throw "MSVC toolset not found." }
$msvc = $msvcDir.FullName

$kits = Join-Path $ProgFilesX86 "Windows Kits\10"
$kver = (Get-ChildItem (Join-Path $kits "Include") -Directory | Sort-Object Name -Descending | Select-Object -First 1).Name

$env:PATH    = "$BloodBin;$LlvmBin;$msvc\bin\Hostx64\x64;$kits\bin\$kver\x64;$env:PATH"
$env:INCLUDE = "$msvc\include;$kits\Include\$kver\ucrt;$kits\Include\$kver\shared;$kits\Include\$kver\um;$kits\Include\$kver\winrt"
$env:LIB     = "$msvc\lib\x64;$kits\Lib\$kver\ucrt\x64;$kits\Lib\$kver\um\x64"

New-Item -ItemType Directory -Force -Path $LibDir | Out-Null

$t0 = Get-Date
Write-Host "==> Building threert_assets_native.dll (Blood x64 -O3 cdylib)..."
Push-Location $NativeRoot
try {
    & blood.exe build threert_assets_cabi --emit cdylib --release --opt 3 --emit-header $OutHdr -o $OutDll
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}

if (-not (Test-Path $OutDll) -or -not (Test-Path $OutLib) -or -not (Test-Path $OutHdr)) {
    throw "Expected threert_assets_native artifacts missing under $LibDir"
}
$elapsed = [math]::Round(((Get-Date) - $t0).TotalSeconds, 2)
Write-Host ("==> Built {0} ({1:N1} KB) in {2}s" -f $OutDll, ((Get-Item $OutDll).Length / 1KB), $elapsed)
