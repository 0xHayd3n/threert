param(
    [Parameter(Position = 0)]
    [ValidateSet("test", "check", "build", "bench")]
    [string]$Mode = "bench"
)

$ErrorActionPreference = "Stop"
$srcWin = $PSScriptRoot
$wasmOutWin = Join-Path (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path "wasm\threert_blood.wasm"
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
        node "$srcWin\bench-vs-rust.mjs"
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}
