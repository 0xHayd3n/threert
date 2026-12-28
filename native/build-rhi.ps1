param(
    [switch]$Clean,
    [ValidateSet("Release", "RelWithDebInfo", "Debug")]
    [string]$Config = "Release"
)

$ErrorActionPreference = "Stop"
$NativeRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$RhiCppDir  = Join-Path $NativeRoot "pkgs\threert_rhi\cpp"
$BuildDir   = Join-Path $NativeRoot "out\rhi-build"
$OutLib     = Join-Path $NativeRoot "pkgs\threert_rhi\lib\threert_rhi.lib"

$ProgFiles    = $env:ProgramFiles
$ProgFilesX86 = ${env:ProgramFiles(x86)}

# Locate VS 2022 MSVC, CMake, Ninja
$vsCommunity = Join-Path $ProgFiles "Microsoft Visual Studio\2022\Community"
$vsBuildTools = Join-Path $ProgFilesX86 "Microsoft Visual Studio\2022\BuildTools"
$vsInstall = if (Test-Path $vsCommunity) { $vsCommunity } elseif (Test-Path $vsBuildTools) { $vsBuildTools } else { $null }
if (-not $vsInstall) { throw "Visual Studio 2022 not found." }

$msvcDir = Get-ChildItem (Join-Path $vsInstall "VC\Tools\MSVC") -Directory | Sort-Object Name -Descending | Select-Object -First 1
if (-not $msvcDir) { throw "MSVC toolset not found." }
$msvc = $msvcDir.FullName

$cmakeExe = Join-Path $vsInstall "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
$ninjaExe = Join-Path $vsInstall "Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
if (-not (Test-Path $cmakeExe)) { throw "cmake.exe not found at $cmakeExe" }
if (-not (Test-Path $ninjaExe)) { throw "ninja.exe not found at $ninjaExe" }

# Locate Windows Kits 10 & DXC (prefer official DirectXShaderCompiler with SPIR-V CodeGen)
$kits = Join-Path $ProgFilesX86 "Windows Kits\10"
$kitVerDir = Get-ChildItem (Join-Path $kits "Include") -Directory | Sort-Object Name -Descending | Select-Object -First 1
if (-not $kitVerDir) { throw "Windows Kits 10 not found." }
$kver = $kitVerDir.Name
$vendoredDxc = Join-Path $NativeRoot "third_party\dxc\bin\x64\dxc.exe"
$dxcExe = if (Test-Path $vendoredDxc) { $vendoredDxc } else { Join-Path $kits "bin\$kver\x64\dxc.exe" }
if (-not (Test-Path $dxcExe)) { throw "dxc.exe not found at $dxcExe" }

# Prefer MSVC cl.exe + lib.exe so C++20 ABI matches Blood's MSVC CRT (/MD) cleanly
$clExe  = Join-Path $msvc "bin\Hostx64\x64\cl.exe"
$libExe = Join-Path $msvc "bin\Hostx64\x64\lib.exe"

$env:PATH    = "$msvc\bin\Hostx64\x64;$kits\bin\$kver\x64;$(Split-Path $ninjaExe);$(Split-Path $cmakeExe);$env:PATH"
$env:INCLUDE = "$msvc\include;$kits\Include\$kver\ucrt;$kits\Include\$kver\shared;$kits\Include\$kver\um;$kits\Include\$kver\winrt"
$env:LIB     = "$msvc\lib\x64;$kits\Lib\$kver\ucrt\x64;$kits\Lib\$kver\um\x64"

if ($Clean -and (Test-Path $BuildDir)) {
    Remove-Item -Recurse -Force $BuildDir
}

$t0 = Get-Date
if (-not (Test-Path (Join-Path $BuildDir "build.ninja"))) {
    Write-Host "==> Configuring threert_rhi ($Config, Ninja + MSVC + DXC SM 6.6)..."
    & $cmakeExe -S $RhiCppDir -B $BuildDir -G Ninja `
        "-DCMAKE_BUILD_TYPE=$Config" `
        "-DCMAKE_CXX_COMPILER=$($clExe -replace '\\','/')" `
        "-DCMAKE_C_COMPILER=$($clExe -replace '\\','/')" `
        "-DDXC_EXECUTABLE=$($dxcExe -replace '\\','/')" `
        "-DLIB_TOOL=$($libExe -replace '\\','/')"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "==> Building threert_rhi (NVRHI DX12 + meshoptimizer + DXC dual DXIL/SPIR-V)..."
& $cmakeExe --build $BuildDir --target threert_rhi_bundle
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (-not (Test-Path $OutLib)) { throw "Expected merged static archive not created: $OutLib" }
$elapsed = [math]::Round(((Get-Date) - $t0).TotalSeconds, 2)
$sizeKb = [math]::Round((Get-Item $OutLib).Length / 1KB, 1)
Write-Host "==> Built $OutLib ($sizeKb KB) in ${elapsed}s"
