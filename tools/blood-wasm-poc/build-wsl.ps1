param(
    [Parameter(Position = 0)]
    [ValidateSet("test", "check", "build", "bench")]
    [string]$Mode = "bench"
)

$ErrorActionPreference = "Stop"
$srcWin = $PSScriptRoot
$wasmOutWin = Join-Path (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path "wasm\threert_blood.wasm"
$outDirWin = Join-Path $srcWin "out"

# Prefer native Windows Blood toolchain (e.g., Blood 0.0.22 + LLVM 23) when installed,
# falling back cleanly to WSL Ubuntu-24.04 when only WSL Blood is available.
function Find-NativeBlood {
    $candidates = @(
        (Join-Path $env:USERPROFILE ".blood\bin\blood.exe"),
        (Get-Command blood -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -ErrorAction SilentlyContinue)
    )
    foreach ($c in $candidates) {
        if ($c -and (Test-Path $c)) { return $c }
    }
    return $null
}

$nativeBlood = Find-NativeBlood
if ($nativeBlood) {
    $llvmBin = Join-Path $env:USERPROFILE ".llvm\bin"
    if (Test-Path $llvmBin) {
        $env:PATH = "$llvmBin;$env:PATH"
    }
    $shimDir = $null
    try {
        # Blood invokes wasm-ld.exe for wasm32 builds; if only lld.exe (LLVM 23) is present,
        # stage a temporary wasm-ld.exe copy pointing BLOOD_WASM_LD at the matching LLD version.
        if (-not $env:BLOOD_WASM_LD -and (Test-Path (Join-Path $llvmBin "lld.exe"))) {
            $nativeWasmLd = Join-Path $llvmBin "wasm-ld.exe"
            if (Test-Path $nativeWasmLd) {
                $env:BLOOD_WASM_LD = $nativeWasmLd
            } else {
                $shimDir = Join-Path ([System.IO.Path]::GetTempPath()) ("blood-wasm-ld-" + [System.Guid]::NewGuid().ToString("N"))
                New-Item -ItemType Directory -Force -Path $shimDir | Out-Null
                $shimExe = Join-Path $shimDir "wasm-ld.exe"
                Copy-Item -Force (Join-Path $llvmBin "lld.exe") $shimExe
                $env:BLOOD_WASM_LD = $shimExe
            }
        }

        Push-Location $srcWin
        try {
            New-Item -ItemType Directory -Force -Path $outDirWin | Out-Null
            switch ($Mode) {
                "test" {
                    & $nativeBlood test
                    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
                }
                "check" {
                    & $nativeBlood check
                    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
                }
                "build" {
                    $tmpOut = Join-Path $outDirWin "threert_blood_poc.wasm"
                    & $nativeBlood build threert_blood_poc --target wasm32-unknown-unknown --emit cdylib --release --opt 3 -o $tmpOut
                    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
                    Copy-Item -Force $tmpOut $wasmOutWin
                    $len = (Get-Item $wasmOutWin).Length
                    Write-Host ("Built {0} ({1:N0} bytes / {2:N1} KB)" -f $wasmOutWin, $len, ($len / 1024.0))
                }
                "bench" {
                    & $nativeBlood test
                    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
                    $tmpOut = Join-Path $outDirWin "threert_blood_poc.wasm"
                    & $nativeBlood build threert_blood_poc --target wasm32-unknown-unknown --emit cdylib --release --opt 3 -o $tmpOut
                    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
                    Copy-Item -Force $tmpOut $wasmOutWin
                    node (Join-Path $srcWin "bench-vs-rust.mjs")
                    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
                }
            }
        } finally {
            Pop-Location
        }
        exit 0
    } finally {
        if ($shimDir -and (Test-Path $shimDir)) {
            Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $shimDir
        }
    }
}

# Fallback: WSL Ubuntu-24.04 Blood toolchain
$srcWsl = (wsl -d Ubuntu-24.04 -- wslpath -a $srcWin.Replace("\", "/")).Trim()
$wasmOutWsl = (wsl -d Ubuntu-24.04 -- wslpath -a $wasmOutWin.Replace("\", "/")).Trim()
$workDir = '$HOME/blood-work/threert_blood_poc'

function Invoke-WslBlood([string]$Cmd) {
    $tmp = [System.IO.Path]::GetTempFileName()
    try {
        [System.IO.File]::WriteAllText($tmp, "#!/usr/bin/env bash`nset -euo pipefail`nexport PATH=`"/usr/local/bin:`$HOME/.local/blood:`$PATH`"`n$Cmd`n", (New-Object System.Text.UTF8Encoding($false)))
        $tmpWsl = (wsl -d Ubuntu-24.04 -- wslpath -a $tmp.Replace("\", "/")).Trim()
        wsl -d Ubuntu-24.04 -- bash $tmpWsl
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } finally {
        Remove-Item -Force -ErrorAction SilentlyContinue $tmp
    }
}

$syncCmd = @"
WORK="$workDir"
mkdir -p "`$WORK" "$srcWsl/out"
cp "$srcWsl"/*.blood "`$WORK/"
if [ -f "$srcWsl/package.lock" ]; then cp "$srcWsl/package.lock" "`$WORK/"; fi
cd "`$WORK"
"@

switch ($Mode) {
    "test" { Invoke-WslBlood "$syncCmd`nblood test" }
    "check" { Invoke-WslBlood "$syncCmd`nblood check" }
    "build" {
        Invoke-WslBlood "$syncCmd`nblood build threert_blood_poc --target wasm32-unknown-unknown --emit cdylib --release --opt 3 -o `"`$WORK/threert_blood_poc.wasm`"`ncp `"`$WORK/threert_blood_poc.wasm`" `"$srcWsl/out/threert_blood_poc.wasm`"`ncp `"`$WORK/threert_blood_poc.wasm`" `"$wasmOutWsl`"`nls -lh `"$wasmOutWsl`""
    }
    "bench" {
        Invoke-WslBlood "$syncCmd`nblood test`nblood build threert_blood_poc --target wasm32-unknown-unknown --emit cdylib --release --opt 3 -o `"`$WORK/threert_blood_poc.wasm`"`ncp `"`$WORK/threert_blood_poc.wasm`" `"$srcWsl/out/threert_blood_poc.wasm`"`ncp `"`$WORK/threert_blood_poc.wasm`" `"$wasmOutWsl`""
        node (Join-Path $srcWin "bench-vs-rust.mjs")
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}
