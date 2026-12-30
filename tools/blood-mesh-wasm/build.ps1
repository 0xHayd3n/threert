param(
    [Parameter(Position = 0)]
    [ValidateSet('check', 'test', 'prove', 'build', 'bench', 'compare', 'verify', 'smoke')]
    [string]$Mode = 'build'
)

$ErrorActionPreference = 'Stop'
$blood = Join-Path $env:USERPROFILE '.blood\bin\blood.exe'
$llvm = Join-Path $env:USERPROFILE '.llvm\bin'
$target = 'wasm32-unknown-unknown'
$installed = Join-Path $PSScriptRoot '..\..\wasm\threert_mesh.wasm'
$runner = Join-Path $PSScriptRoot 'run-mesh-blood.mjs'
$work = Join-Path $PSScriptRoot ('.build-' + [guid]::NewGuid().ToString('N'))
$oldPath = $env:PATH
$oldLd = $env:BLOOD_WASM_LD
$oldCache = $env:BLOOD_NO_VERDICT_CACHE
$winner = '3' # See the interleaved measurements in README.md.

function Invoke-Blood {
    & $blood @args
    if ($LASTEXITCODE -ne 0) { throw "Blood failed: $args" }
}

function Invoke-Runner {
    & node --experimental-wasm-type-reflection $runner @args
    if ($LASTEXITCODE -ne 0) { throw "Wasm verification failed: $args" }
}

function Test-Kernels {
    $names = @(Get-Content 'prove_kernels.txt' | ForEach-Object { $_.Trim() } | Where-Object { $_ -and !$_.StartsWith('#') })
    if (!$names.Count) { throw 'Empty proof manifest' }
    $report = & $blood profile @names --prove --target $target --no-color
    if ($LASTEXITCODE -ne 0) { throw 'Blood proof pass failed' }
    $counts = @{}
    $total = 0
    foreach ($line in $report) {
        if ($line -match '^def (\S+) ') { $name = $Matches[1]; $counts[$name] = 0 }
        if ($line -cmatch '\bCHECKED\b') { throw "Residual check in ${name}: $line" }
        if ($line -cmatch '\bPROVED\b') { $counts[$name]++; $total++ }
    }
    foreach ($name in $names) {
        if (!$counts[$name]) { throw "Missing or empty proof: $name" }
        Write-Host "$name : $($counts[$name]) proved, 0 checked"
    }
    if ($counts.Count -ne $names.Count -or !($report -match "^$total proved, 0 checked")) { throw 'Inconsistent proof summary' }
    Write-Host "$($names.Count) kernels: $total proved, 0 checked"
}

function Build-Variant([string]$Opt) {
    $flags = @('--release', '--opt', $Opt)
    if ($Opt -ne '3') { $flags += @('--lto', 'thin') }
    Invoke-Blood build threert_mesh_wasm --target $target --emit cdylib @flags --frozen -o (Join-Path $work "$Opt.wasm")
}

Push-Location $PSScriptRoot
try {
    if ($Mode -in 'smoke', 'bench') { Invoke-Runner $Mode $installed; return }
    $env:PATH = "$llvm;$oldPath"
    if (!(Test-Path $blood)) { throw "Missing Blood compiler: $blood" }
    $forbidden = '\b' + 'un' + 'safe' + '\b'
    if (Get-ChildItem -File -Filter '*.blood' | Select-String -Pattern $forbidden) { throw 'Disallowed source token' }
    Invoke-Blood pkg fetch --frozen
    Invoke-Blood check
    if ($Mode -in 'test', 'verify') {
        $env:BLOOD_NO_VERDICT_CACHE = '1'
        Invoke-Blood test --dev --frozen
        Invoke-Blood test --release --frozen
        Invoke-Blood test --guard --frozen
        $asan = Get-ChildItem "$llvm\..\lib\clang\*\lib\windows\clang_rt.asan_dynamic-x86_64.dll" | Select-Object -Last 1
        if (!$asan) { throw 'Missing LLVM AddressSanitizer runtime' }
        $env:PATH = "$($asan.DirectoryName);$env:PATH"
        Invoke-Blood test --asan --frozen
        foreach ($lane in '--dev', '--release', '--guard', '--asan') {
            Invoke-Blood test --seeds 0:64 -k 'property:' $lane --frozen
        }
    }
    if ($Mode -in 'prove', 'verify') { Test-Kernels }
    if ($Mode -in 'check', 'test', 'prove') { return }

    New-Item -ItemType Directory -Path $work | Out-Null
    if (!$env:BLOOD_WASM_LD) {
        $ld = Join-Path $llvm 'wasm-ld.exe'
        if (!(Test-Path $ld)) {
            $ld = Join-Path $work 'wasm-ld.exe'
            Copy-Item (Join-Path $llvm 'lld.exe') $ld
        }
        $env:BLOOD_WASM_LD = $ld
    }
    if ($Mode -eq 'compare') {
        foreach ($opt in '3', 's', 'z') { Build-Variant $opt }
        Invoke-Runner measure "$work\3.wasm" "$work\s.wasm" "$work\z.wasm"
    } else {
        Build-Variant $winner
        $module = Join-Path $work "$winner.wasm"
        Invoke-Runner smoke $module
        Copy-Item -Force $module $installed
        Write-Host "Installed $installed ($((Get-Item $installed).Length) bytes)"
    }
} finally {
    $env:PATH = $oldPath
    $env:BLOOD_WASM_LD = $oldLd
    $env:BLOOD_NO_VERDICT_CACHE = $oldCache
    if (Test-Path $work) { Remove-Item -Force -Recurse $work }
    Pop-Location
}
