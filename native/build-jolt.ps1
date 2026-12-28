param(
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$NativeRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$SrcDir = Join-Path $NativeRoot "pkgs\threert_physics\cpp"
$BuildDir = Join-Path $NativeRoot "out\jolt-build"
$OutLib = Join-Path $NativeRoot "pkgs\threert_physics\lib\threert_jolt.lib"

if ($Clean -and (Test-Path $BuildDir)) {
    Remove-Item -Recurse -Force $BuildDir
}

$ProgFiles = $env:ProgramFiles
$ProgFilesX86 = ${env:ProgramFiles(x86)}
$vsRoot = Join-Path $ProgFiles "Microsoft Visual Studio\2022\Community\VC\Tools\MSVC"
if (-not (Test-Path $vsRoot)) { $vsRoot = Join-Path $ProgFilesX86 "Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC" }
$msvcDir = Get-ChildItem $vsRoot -Directory | Sort-Object Name -Descending | Select-Object -First 1
if (-not $msvcDir) { throw "MSVC toolset not found." }
$msvc = $msvcDir.FullName

$kits = Join-Path $ProgFilesX86 "Windows Kits\10"
$kitVerDir = Get-ChildItem (Join-Path $kits "Include") -Directory | Sort-Object Name -Descending | Select-Object -First 1
if (-not $kitVerDir) { throw "Windows Kits 10 not found." }
$kver = $kitVerDir.Name

$cmakeExe = $null
foreach ($c in @(
    (Join-Path $ProgFiles "Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"),
    (Join-Path $ProgFiles "CMake\bin\cmake.exe")
)) { if (Test-Path $c) { $cmakeExe = $c; break } }
if (-not $cmakeExe) { $cmakeExe = (Get-Command cmake.exe).Source }

$ninjaExe = $null
foreach ($c in @(
    (Join-Path $ProgFiles "Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe")
)) { if (Test-Path $c) { $ninjaExe = $c; break } }
if (-not $ninjaExe) { $ninjaExe = (Get-Command ninja.exe -ErrorAction SilentlyContinue).Source }

$oldPath = $env:PATH; $oldInc = $env:INCLUDE; $oldLib = $env:LIB
$env:PATH = "$msvc\bin\Hostx64\x64;$kits\bin\$kver\x64;$env:PATH"
$env:INCLUDE = "$msvc\include;$kits\Include\$kver\ucrt;$kits\Include\$kver\shared;$kits\Include\$kver\um;$kits\Include\$kver\winrt"
$env:LIB = "$msvc\lib\x64;$kits\Lib\$kver\ucrt\x64;$kits\Lib\$kver\um\x64"

Write-Host "==> Building threert_jolt (Jolt Physics v5.3.0 static archive)..."
$sw = [Diagnostics.Stopwatch]::StartNew()
try {
    if (-not (Test-Path (Join-Path $BuildDir "build.ninja"))) {
        $genArgs = @("-S", $SrcDir, "-B", $BuildDir, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_COMPILER=cl.exe")
        if ($ninjaExe) { $genArgs += "-DCMAKE_MAKE_PROGRAM=$ninjaExe" }
        & $cmakeExe @genArgs
        if ($LASTEXITCODE -ne 0) { throw "CMake configure for threert_jolt failed (exit $LASTEXITCODE)" }
    }
    & $cmakeExe --build $BuildDir --target threert_jolt_bundle
    if ($LASTEXITCODE -ne 0) { throw "CMake build for threert_jolt failed (exit $LASTEXITCODE)" }
}
finally {
    $env:PATH = $oldPath; $env:INCLUDE = $oldInc; $env:LIB = $oldLib
}
$sw.Stop()
Write-Host "==> Built $OutLib ($([math]::Round((Get-Item $OutLib).Length / 1KB, 1)) KB) in $([math]::Round($sw.Elapsed.TotalSeconds, 2))s"
