param(
    [ValidateSet("Release", "RelWithDebInfo", "Debug")]
    [string]$Config = "Release"
)

$ErrorActionPreference = "Stop"
$BenchDir   = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot   = Resolve-Path (Join-Path $BenchDir "..\..")
$NativeRoot = Join-Path $RepoRoot "native"
$RhiInc     = Join-Path $NativeRoot "pkgs\threert_rhi\cpp"
$RhiLib     = Join-Path $NativeRoot "pkgs\threert_rhi\lib\threert_rhi.lib"
$OutDir     = Join-Path $NativeRoot "out"
$OutExe     = Join-Path $OutDir "threert_rhi_bench.exe"

# An archive may predate a shader, source or configuration change.
& (Join-Path $NativeRoot "build-rhi.ps1") -Config $Config
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$ProgFiles    = $env:ProgramFiles
$ProgFilesX86 = ${env:ProgramFiles(x86)}
$vsCommunity  = Join-Path $ProgFiles "Microsoft Visual Studio\2022\Community"
$vsBuildTools = Join-Path $ProgFilesX86 "Microsoft Visual Studio\2022\BuildTools"
$vsInstall    = if (Test-Path $vsCommunity) { $vsCommunity } elseif (Test-Path $vsBuildTools) { $vsBuildTools } else { $null }
if (-not $vsInstall) { throw "Visual Studio 2022 not found." }

$msvc = (Get-ChildItem (Join-Path $vsInstall "VC\Tools\MSVC") -Directory | Sort-Object Name -Descending | Select-Object -First 1).FullName
$kits = Join-Path $ProgFilesX86 "Windows Kits\10"
$kver = (Get-ChildItem (Join-Path $kits "Include") -Directory | Sort-Object Name -Descending | Select-Object -First 1).Name

$clExe = Join-Path $msvc "bin\Hostx64\x64\cl.exe"
$env:PATH    = "$msvc\bin\Hostx64\x64;$kits\bin\$kver\x64;$env:PATH"
$env:INCLUDE = "$msvc\include;$kits\Include\$kver\ucrt;$kits\Include\$kver\shared;$kits\Include\$kver\um;$kits\Include\$kver\winrt"
$env:LIB     = "$msvc\lib\x64;$kits\Lib\$kver\ucrt\x64;$kits\Lib\$kver\um\x64"

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$objPath = Join-Path $OutDir "threert_rhi_bench.obj"
$srcPath = Join-Path $BenchDir "rhi_bench.cpp"

Write-Host "==> Building threert_rhi_bench.exe ($Config, MSVC C++20)..."
& $clExe /nologo /std:c++20 /O2 /EHsc /MD /W3 "/I$RhiInc" "/Fo$objPath" "/Fe$OutExe" $srcPath `
    $RhiLib d3d12.lib dxgi.lib dxguid.lib dcomp.lib user32.lib
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "==> Built $OutExe ($([math]::Round((Get-Item $OutExe).Length / 1KB, 1)) KB)"
