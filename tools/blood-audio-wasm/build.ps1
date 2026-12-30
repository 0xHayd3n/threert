param(
    [Parameter(Position = 0)]
    [ValidateSet('check', 'test', 'prove', 'build', 'bench', 'compare', 'verify', 'smoke')]
    [string]$Mode = 'build',
    [ValidateSet('3', 's', 'z')]
    [string]$OptLevel = '3',
    [ValidateSet('none', 'thin')]
    [string]$Lto = 'none'
)

$ErrorActionPreference = 'Stop'
$blood = Join-Path $env:USERPROFILE '.blood\bin\blood.exe'
$llvm = Join-Path $env:USERPROFILE '.llvm\bin'
$target = 'wasm32-unknown-unknown'
$installed = Join-Path $PSScriptRoot '..\..\wasm\threert_audio.wasm'
$runner = Join-Path $PSScriptRoot 'run-audio-blood.mjs'
$work = Join-Path $PSScriptRoot ('.build-' + [guid]::NewGuid().ToString('N'))
$oldPath = $env:PATH
$oldLd = $env:BLOOD_WASM_LD
$oldCache = $env:BLOOD_NO_VERDICT_CACHE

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
    $report = & $blood profile @names --prove --json --target $target --frozen
    if ($LASTEXITCODE -ne 0) { throw 'Blood proof pass failed' }
    $proof = ($report -join "`n") | ConvertFrom-Json
    $total = 0
    foreach ($name in $names) {
        $defs = @($proof.defs | Where-Object { $_.name -ceq $name })
        if ($defs.Count -ne 1 -or $defs[0].proved -lt 1 -or $defs[0].checked -ne 0) { throw "Missing, empty or incomplete proof: $name" }
        $total += $defs[0].proved
        Write-Host "$name : $($defs[0].proved) proved, 0 checked"
    }
    if (!$proof.ok -or $proof.defs.Count -ne $names.Count -or $proof.proved -ne $total -or $proof.checked -ne 0) { throw 'Inconsistent proof summary' }
    Write-Host "$($names.Count) kernels: $total proved, 0 checked"
}

function Build-Variant([string]$Opt, [string]$Link) {
    $flags = @('--release', '--opt', $Opt)
    if ($Link -eq 'thin') { $flags += @('--lto', 'thin') }
    Invoke-Blood build threert_audio_wasm --target $target --emit cdylib @flags --frozen -o (Join-Path $work "$Opt.wasm")
}

Push-Location $PSScriptRoot
try {
    if ($Mode -in 'smoke', 'bench') { Invoke-Runner $Mode $installed; return }
    $env:PATH = "$llvm;$oldPath"
    if (!(Test-Path $blood)) { throw "Missing Blood compiler: $blood" }
    $forbidden = '\b' + 'un' + 'safe' + '\b'
    if (Get-ChildItem -File -Force | Select-String -Pattern $forbidden) { throw 'Disallowed source token' }
    Invoke-Blood pkg fetch --frozen
    Invoke-Blood check
    if ($Mode -in 'test', 'verify') {
        $env:BLOOD_NO_VERDICT_CACHE = '1'
        $asan = Join-Path $llvm '..\lib\clang\23\lib\windows'
        if (!(Test-Path (Join-Path $asan 'clang_rt.asan_dynamic-x86_64.dll'))) { throw 'Missing LLVM 23 ASan runtime' }
        $env:PATH = "$asan;$env:PATH"
        foreach ($lane in '--dev', '--release', '--guard', '--asan') {
            Write-Host "Native suite $lane"
            Invoke-Blood test $lane --frozen
            Write-Host "Native shrinking properties $lane --seeds 0:64"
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
        Build-Variant '3' 'none'
        Build-Variant 's' 'thin'
        Build-Variant 'z' 'thin'
        Invoke-Runner measure "$work\3.wasm" "$work\s.wasm" "$work\z.wasm"
    } else {
        Build-Variant $OptLevel $Lto
        $module = Join-Path $work "$OptLevel.wasm"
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
