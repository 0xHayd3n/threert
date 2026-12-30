# Restore only the Git sources. See deps.json/manualSdks for separately licensed SDKs.
$ErrorActionPreference = 'Stop'
$manifest = Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot 'deps.json') | ConvertFrom-Json
$root = Join-Path $PSScriptRoot 'third_party'
New-Item -ItemType Directory -Force -Path $root | Out-Null

function Invoke-Git {
    & git -C $dir @args
    if ($LASTEXITCODE -ne 0) { throw "Git failed in ${dir}: $args" }
}

foreach ($dep in $manifest.sources) {
    $dir = Join-Path $root $dep.directory
    $sha = $dep.commit
    if ($sha -notmatch '^[0-9a-f]{40}$') { throw "Invalid commit for $($dep.name)" }
    if (!(Test-Path -LiteralPath $dir)) {
        New-Item -ItemType Directory -Path $dir | Out-Null
        Invoke-Git init --quiet
        Invoke-Git remote add origin $dep.url
    }
    if (!(Test-Path -LiteralPath (Join-Path $dir '.git')) -or (Invoke-Git config --get remote.origin.url) -ne $dep.url) {
        throw "Not the expected checkout: $dir. Move it aside and retry."
    }
    $head = & git -C $dir rev-parse --verify --quiet HEAD
    if ($head -ne $sha) {
        if (Invoke-Git status --porcelain) { throw "Refusing to replace local edits in $dir" }
        & git -C $dir rev-parse --quiet --verify "${sha}^{commit}" | Out-Null
        if ($LASTEXITCODE -ne 0) { Invoke-Git fetch --no-tags --depth=1 origin $sha }
        Invoke-Git checkout --quiet --detach $sha
    }
    if ((Invoke-Git rev-parse HEAD) -ne $sha) { throw "Unexpected revision in $dir" }

    $expected = $sha
    if ($dep.patch) {
        $patch = Join-Path $PSScriptRoot $dep.patch
        # Build the expected tree in a throwaway index. Never reset the user's index or files.
        $savedIndex = $env:GIT_INDEX_FILE
        $env:GIT_INDEX_FILE = Join-Path ([IO.Path]::GetTempPath()) ([IO.Path]::GetRandomFileName())
        try {
            Invoke-Git read-tree $sha
            Invoke-Git apply --cached --check $patch
            Invoke-Git apply --cached $patch
            $expected = Invoke-Git write-tree
        } finally {
            Remove-Item -Force -ErrorAction SilentlyContinue -LiteralPath $env:GIT_INDEX_FILE
            $env:GIT_INDEX_FILE = $savedIndex
        }
        & git -C $dir diff --quiet $sha --
        if ($LASTEXITCODE -eq 0) {
            Invoke-Git apply --check $patch
            Invoke-Git apply $patch
        }
    }
    & git -C $dir diff --quiet $expected --
    if ($LASTEXITCODE -ne 0) { throw "Unexpected source changes in $dir. Preserve local work and move the checkout aside before retrying." }
    Write-Host "Verified $($dep.name) @ $sha $($dep.patch)"
}
