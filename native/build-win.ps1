param(
    [ValidateSet("check", "test", "build", "smoke", "run")]
    [string]$Action = "smoke",
    [string]$SmokeOut = ""
)

$ErrorActionPreference = "Stop"
$NativeRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$OutDir = Join-Path $NativeRoot "out"
$ExePath = Join-Path $OutDir "threert_app.exe"
$WgpuDll = Join-Path $NativeRoot "pkgs\threert_wgpu\vendor\wgpu-native\lib\wgpu_native.dll"

$ProgFiles = $env:ProgramFiles
$ProgFilesX86 = ${env:ProgramFiles(x86)}

# Locate Blood compiler
$BloodBin = $null
foreach ($c in @("$env:USERPROFILE\.blood\bin", (Join-Path $ProgFiles "Blood\bin"))) {
    if (Test-Path (Join-Path $c "blood.exe")) { $BloodBin = $c; break }
}
if (-not $BloodBin) { throw "blood.exe not found. Install Windows Blood into $env:USERPROFILE\.blood\bin" }

# Locate Windows MSVC LLVM (clang.exe + lld-link.exe)
$LlvmBin = $null
foreach ($c in @("$env:USERPROFILE\.llvm\bin", (Join-Path $ProgFiles "LLVM\bin"))) {
    if ((Test-Path (Join-Path $c "clang.exe")) -and (Test-Path (Join-Path $c "lld-link.exe"))) {
        $LlvmBin = $c; break
    }
}
if (-not $LlvmBin) { throw "Windows LLVM (clang.exe + lld-link.exe) not found in $env:USERPROFILE\.llvm\bin or LLVM\bin" }

# Locate Visual Studio 2022 MSVC & Windows Kits 10
$vsRoot = Join-Path $ProgFiles "Microsoft Visual Studio\2022\Community\VC\Tools\MSVC"
if (-not (Test-Path $vsRoot)) { $vsRoot = Join-Path $ProgFilesX86 "Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC" }
$msvcDir = Get-ChildItem $vsRoot -Directory | Sort-Object Name -Descending | Select-Object -First 1
if (-not $msvcDir) { throw "MSVC toolset not found under $vsRoot" }
$msvc = $msvcDir.FullName

$kits = Join-Path $ProgFilesX86 "Windows Kits\10"
$kitVerDir = Get-ChildItem (Join-Path $kits "Include") -Directory | Sort-Object Name -Descending | Select-Object -First 1
if (-not $kitVerDir) { throw "Windows Kits 10 headers not found under $kits\Include" }
$kver = $kitVerDir.Name

$env:PATH = "$BloodBin;$LlvmBin;$msvc\bin\Hostx64\x64;$kits\bin\$kver\x64;$NativeRoot\pkgs\threert_wgpu\vendor\wgpu-native\lib;$env:PATH"
$env:INCLUDE = "$msvc\include;$kits\Include\$kver\ucrt;$kits\Include\$kver\shared;$kits\Include\$kver\um;$kits\Include\$kver\winrt"
$env:LIB = "$msvc\lib\x64;$kits\Lib\$kver\ucrt\x64;$kits\Lib\$kver\um\x64"

if (-not (Test-Path $WgpuDll)) {
    throw "Missing wgpu_native.dll at $WgpuDll (stage wgpu-native Windows MSVC SDK first)"
}

# Build / refresh threert_rhi.lib (NVRHI DX12 + meshoptimizer + DXC SM 6.6 dual DXIL/SPIR-V)
$BuildRhiScript = Join-Path $NativeRoot "build-rhi.ps1"
if (Test-Path $BuildRhiScript) {
    & $BuildRhiScript
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# Phase 6B: Build / refresh threert_jolt.lib (Jolt Physics v5.3.0 static archive)
$BuildJoltScript = Join-Path $NativeRoot "build-jolt.ps1"
if (Test-Path $BuildJoltScript) {
    & $BuildJoltScript
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$AgilityCoreDll = Join-Path $NativeRoot "third_party\agility-sdk\bin\x64\D3D12Core.dll"

Push-Location $NativeRoot
try {
    if ($Action -eq "check") {
        blood.exe check
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    elseif ($Action -eq "test") {
        blood.exe check
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        blood.exe test
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    elseif ($Action -eq "build" -or $Action -eq "smoke" -or $Action -eq "run") {
        New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
        blood.exe build threert_app.main --release -o $ExePath
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        Copy-Item -Force $WgpuDll (Join-Path $OutDir "wgpu_native.dll")
        if (Test-Path $AgilityCoreDll) {
            $D3d12Out = Join-Path $OutDir "D3D12"
            New-Item -ItemType Directory -Force -Path $D3d12Out | Out-Null
            Copy-Item -Force $AgilityCoreDll (Join-Path $D3d12Out "D3D12Core.dll")
        }
        $PhononDll = Join-Path $NativeRoot "third_party\steamaudio\bin\x64\phonon.dll"
        if (Test-Path $PhononDll) {
            $AudioOut = Join-Path $OutDir "audio"
            New-Item -ItemType Directory -Force -Path $AudioOut | Out-Null
            Copy-Item -Force $PhononDll (Join-Path $AudioOut "phonon.dll")
        }
        $UpscalerOut = Join-Path $OutDir "upscalers"
        New-Item -ItemType Directory -Force -Path $UpscalerOut | Out-Null
        foreach ($sub in @("third_party\fidelityfx\bin", "third_party\streamline\bin", "third_party\xess\bin")) {
            $src = Join-Path $NativeRoot $sub
            if (Test-Path $src) {
                Get-ChildItem $src -Filter "*.dll" -ErrorAction SilentlyContinue | ForEach-Object {
                    Copy-Item -Force $_.FullName (Join-Path $UpscalerOut $_.Name)
                }
            }
        }
        $DstorageSrc = Join-Path $NativeRoot "third_party\dstorage\bin\x64"
        if (Test-Path $DstorageSrc) {
            $DstorageOut = Join-Path $OutDir "dstorage"
            New-Item -ItemType Directory -Force -Path $DstorageOut | Out-Null
            Get-ChildItem $DstorageSrc -Filter "*.dll" -ErrorAction SilentlyContinue | ForEach-Object {
                Copy-Item -Force $_.FullName (Join-Path $DstorageOut $_.Name)
            }
        }
        Write-Host "Built: $ExePath ($([math]::Round((Get-Item $ExePath).Length / 1KB, 1)) KB)"

        if ($Action -eq "smoke") {
            if (-not $SmokeOut) { $SmokeOut = Join-Path $OutDir "phase0_smoke.png" }
            & $ExePath --smoke $SmokeOut
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
            if (-not (Test-Path $SmokeOut)) { throw "Expected smoke PNG not created: $SmokeOut" }
            Write-Host "Smoke PNG: $SmokeOut ($((Get-Item $SmokeOut).Length) bytes)"
        }
        elseif ($Action -eq "run") {
            & $ExePath
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        }
    }
}
finally {
    Pop-Location
}
