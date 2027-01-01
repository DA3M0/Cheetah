# Cheetah installer for Windows — the install.ps1 mirror of install.sh.
#
#   IEX (the remote flow) or .\install.ps1 (the checkout flow).
#   The prerequisites: PowerShell 5.1+ (every Windows 10/11 box), tar.exe
#   (Windows 10 1803+), and the MSVC linker — Visual Studio Build Tools
#   with the C++ workload (the OS's own toolchain gate, the Xcode
#   equivalent; detected via vswhere and guided through winget when
#   absent). Everything else provisions itself:
#
#   - the version resolves live from the GitHub releases API (no pins —
#     the interactive pick on a console session, the latest when piped);
#   - the Rust toolchain resolves live from the channel manifest (the
#     component tarballs, no rustup), the system rustc as the fallback;
#   - the CPU tier probes best-effort (the pwsh 7 Intrinsics API when
#     present, the scalar default otherwise — CHEETAH_FEATURES overrides);
#   - the source: the checkout wins, then the release tag tarball;
#   - the binary installs to %LOCALAPPDATA%\cheetah\bin and the user PATH.
#
# Environment overrides (the install.sh contract, mirrored):
#   CHEETAH_VERSION       the cheetah release tag (default: the newest)
#   CHEETAH_RUST_VERSION  the toolchain pin (default: the current stable)
#   CHEETAH_FEATURES      the cargo feature set (default: the tier probe)
#   CHEETAH_RUST_MIRROR   the static.rust-lang.org mirror base
#   CHEETAH_KEEP          1 = keep the work directory for debugging

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$REPO = "DA3M0/Cheetah"
$WORK = Join-Path $env:TEMP ("cheetah-install-" + [guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Force -Path $WORK | Out-Null

function Log($message) {
    Write-Host "cheetah installer: $message"
}

function Fail($message) {
    Write-Host "cheetah installer: ERROR: $message" -ForegroundColor Red
    if (${env:CHEETAH_KEEP} -eq "1") {
        Log "CHEETAH_KEEP=1 — the work directory stays at $WORK"
    } else {
        Remove-Item -Recurse -Force $WORK -ErrorAction SilentlyContinue
    }
    exit 1
}

function Fetch($url, $outFile) {
    for ($attempt = 1; $attempt -le 5; $attempt++) {
        try {
            Invoke-WebRequest -Uri $url -OutFile $outFile -UseBasicParsing `
                -ErrorAction Stop | Out-Null
            return $true
        } catch {
            Log "the fetch of $url failed (attempt $attempt): $($_.Exception.Message)"
            Start-Sleep -Seconds (3 * $attempt)
        }
    }
    return $false
}

# ── the CPU tier detection ─────────────────────────────────────────────
# The x86_64 tiers probe best-effort: pwsh 7 (the .NET Intrinsics API)
# answers per-extension; Windows PowerShell 5.1 has no ISA surface, so it
# stays scalar (CHEETAH_FEATURES overrides — the avx2/avx512 tiers are the
# 1.6 map: avx2 < avx512 < avx512-vnni, avx-vnni). The documented honest
# default: the scalar build runs everywhere, the probe is an upgrade.
function Detect-Tier {
    $tier = ""
    $pwsh = Get-Command pwsh -ErrorAction SilentlyContinue
    if ($pwsh) {
        $probe = & $pwsh.Source -NoProfile -Command `
            '[System.Runtime.Intrinsics.X86.Avx512F]::IsSupported, [System.Runtime.Intrinsics.X86.Avx2]::IsSupported' 2>$null
        $flags = $probe -split ","
        if ($flags.Count -ge 2) {
            if ($flags[1].Trim() -eq "True") {
                $tier = "avx2"
                if ($flags[0].Trim() -eq "True") { $tier = "avx512" }
            }
        }
    } else {
        Log "no pwsh 7 on PATH — the scalar tier is the safe default (install pwsh or set CHEETAH_FEATURES=avx2 for the wider kernels)"
    }
    return $tier
}

# ── the MSVC linker detection (the OS toolchain gate) ──────────────────
# The msvc target links through Visual Studio's link.exe + the Windows
# SDK — the one prerequisite the installer cannot provision (the Apple
# Xcode equivalent). vswhere locates the VC tools install; without it the
# winget one-liner installs the exact workload, then a re-run finishes.
function Find-Vcvars {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) {
        return $null
    }
    $installPath = & $vswhere -latest -products * `
        -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
        -property installationPath 2>$null
    if (-not $installPath) {
        return $null
    }
    $vcvars = Join-Path $installPath "VC\Auxiliary\Build\vcvars64.bat"
    if (Test-Path $vcvars) {
        return $vcvars
    }
    return $null
}

function Import-Vcvars($vcvars) {
    # The classic env passthrough: vcvars64 sets the whole MSVC+SDK
    # surface in a child cmd; `set` prints it; we mirror it into this
    # session (PATH corrections included).
    $output = cmd /s /c "`"$vcvars`" >nul 2>&1 && set" 2>$null
    foreach ($line in $output) {
        $idx = $line.IndexOf("=")
        if ($idx -gt 0) {
            $name = $line.Substring(0, $idx)
            $value = $line.Substring($idx + 1)
            Set-Item -Path "env:$name" -Value $value
        }
    }
}

# ── the version resolution (the releases-driven flow) ──────────────────
$releasesFile = Join-Path $WORK "releases.json"
if (-not (Fetch "https://api.github.com/repos/${REPO}/releases?per_page=10" $releasesFile)) {
    Fail "the releases query failed — set CHEETAH_VERSION to a release tag and retry"
}
$releases = (Get-Content $releasesFile -Raw | ConvertFrom-Json) |
    ForEach-Object { $_.tag_name } | Where-Object { $_ -match "^v[0-9]" }
$latest = $releases | Select-Object -First 1
if (-not $latest) {
    $latest = if (${env:CHEETAH_VERSION}) { ${env:CHEETAH_VERSION} } else { "v2.1.0" }
    Log "the releases parse failed — falling back to ${latest}"
}

$interactive = -not $env:CI -and [Environment]::UserInteractive
if (${env:CHEETAH_VERSION}) {
    $CHEETAH_VERSION = ${env:CHEETAH_VERSION}
} elseif ($interactive) {
    Log "the detected platform — Windows x86_64"
    $index = 0
    foreach ($tag in $releases) {
        $index++
        $marker = ""
        if ($index -eq 1) { $marker = " (latest)" }
        Write-Host "  ${index}) ${tag}${marker}"
    }
    $choice = Read-Host "Install which version? [1]"
    if (-not $choice) { $choice = "1" }
    if ($choice -notmatch "^[0-9]+$") { $choice = "1" }
    $chosen = ($releases | Select-Object -Index ([int]$choice - 1))
    if (-not $chosen) { $chosen = $latest }
    $CHEETAH_VERSION = $chosen
} else {
    $CHEETAH_VERSION = $latest
    Log "the non-interactive install — the latest release (${latest})"
}
Log "installing ${CHEETAH_VERSION}"

# ── the Rust toolchain (the component tarballs — no rustup) ────────────
# The version resolves live from the channel manifest; the system rustc
# is the fallback (the same stable channel by definition); every stable
# release ships the component tarballs.
#
# The toolchain kind (2.1.1): MSVC is the default target; a GNU gcc on PATH
# with no MSVC switches the whole flow to the GNU triple (the no-MSVC
# machines' path — the CI windows-gnu leg proves the compile).
$TRIPLE = "x86_64-pc-windows-msvc"
$gnuGcc = Get-Command gcc.exe -ErrorAction SilentlyContinue
if (-not (Find-Vcvars) -and $gnuGcc) {
    $TRIPLE = "x86_64-pc-windows-gnu"
    Log "no MSVC — the GNU toolchain detected ($($gnuGcc.Source)); targeting ${TRIPLE}"
}
$DIST_BASE = if (${env:CHEETAH_RUST_MIRROR}) { "${env:CHEETAH_RUST_MIRROR}".TrimEnd("/") + "/dist" } else { "https://static.rust-lang.org/dist" }

function Detect-RustVersion {
    if (${env:CHEETAH_RUST_VERSION}) { return ${env:CHEETAH_RUST_VERSION} }
    $manifestFile = Join-Path $WORK "channel-rust-stable.toml"
    if (-not (Fetch "https://static.rust-lang.org/dist/channel-rust-stable.toml" $manifestFile)) {
        # The manifest is unreachable — the system rustc is the same
        # stable channel by definition; its version names an existing
        # tarball (the 12-30 CI lesson, mirrored from install.sh).
        $rustc = Get-Command rustc -ErrorAction SilentlyContinue
        if ($rustc) {
            $version = (& rustc --version) -replace "^rustc ", "" -replace "-.*", ""
            if ($version) { return $version }
        }
        return $null
    }
    $manifest = Get-Content $manifestFile -Raw
    $section = $manifest -split "(?m)^\[pkg\.rust\]" | Select-Object -Last 1
    $versionLine = ($section -split "`n" | Where-Object { $_ -match "^version" } | Select-Object -First 1)
    if ($versionLine -match 'version = "([^ ()]+)') {
        return $Matches[1]
    }
    return $null
}

$RUST_VERSION = Detect-RustVersion
if (-not $RUST_VERSION) {
    Fail "the Rust toolchain version could not be resolved (set CHEETAH_RUST_VERSION to pin one)"
}
Log "the toolchain — stable ${RUST_VERSION} (resolved live)"

$RUST_DIR = Join-Path $WORK "rust"
New-Item -ItemType Directory -Force -Path $RUST_DIR | Out-Null
$tar = Get-Command tar.exe -ErrorAction SilentlyContinue
if (-not $tar) {
    Fail "tar.exe was not found (Windows 10 1803+ ships it) — the component tarballs need it"
}
foreach ($component in @("rustc", "cargo", "rust-std")) {
    $tarball = "${component}-${RUST_VERSION}-${TRIPLE}.tar.gz"
    $tarballPath = Join-Path $WORK $tarball
    Log "downloading ${tarball}..."
    if (-not (Fetch "${DIST_BASE}/${tarball}" $tarballPath)) {
        Fail "the toolchain download failed from ${DIST_BASE}/${tarball} (set CHEETAH_RUST_MIRROR to a mirror)"
    }
    # The component tarballs nest the prefix one level deeper — strip two
    # to merge them (the install.sh contract, mirrored).
    & $tar.Source -xzf $tarballPath -C $RUST_DIR --strip-components=2
    if ($LASTEXITCODE -ne 0) {
        Fail "the toolchain extraction failed (${tarball})"
    }
    Remove-Item $tarballPath -ErrorAction SilentlyContinue
}
$env:PATH = "$(Join-Path $RUST_DIR "bin");$env:PATH"
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    Fail "the toolchain extraction did not produce bin/cargo"
}

# ── the linker gate (the guidance, not a guess) ────────────────────────
if ($TRIPLE -eq "x86_64-pc-windows-gnu") {
    Log "the GNU cc: $((Get-Command gcc.exe).Source) — linking through the mingw ld"
} else {
    $vcvars = Find-Vcvars
    if (-not $vcvars) {
        Log "the MSVC C++ tools were not found and no GNU gcc is on PATH — two paths:"
        Log "  winget install --id Microsoft.VisualStudio.2022.BuildTools --override `"--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --passive`""
        Log "  (or, lighter)  choco install mingw --version=13.2.0   (the checksummed pinned MinGW-w64; a `gcc.exe` on PATH reroutes this installer to the GNU target)"
        Log "…then re-run this installer."
        Fail "a Windows C toolchain (MSVC or MinGW) is required for the link"
    }
    Log "the MSVC tools: $vcvars"
    Import-Vcvars $vcvars
}

# ── the source: the checkout wins, then the pinned tag tarball ─────────
$SRC = ""
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (Test-Path (Join-Path $scriptDir "Cargo.toml")) {
    $SRC = $scriptDir
    Log "the source: the checkout at $SRC"
}
if (-not $SRC) {
    if ($CHEETAH_VERSION -eq "main") {
        $url = "https://github.com/${REPO}/archive/refs/heads/main.tar.gz"
    } else {
        $url = "https://github.com/${REPO}/archive/refs/tags/${CHEETAH_VERSION}.tar.gz"
    }
    $archive = Join-Path $WORK "source.tar.gz"
    Log "fetching the source archive..."
    if (-not (Fetch $url $archive)) {
        Fail "the source archive download failed from ${url}"
    }
    $srcRoot = Join-Path $WORK "src"
    New-Item -ItemType Directory -Force -Path $srcRoot | Out-Null
    & $tar.Source -xzf $archive -C $srcRoot --strip-components=1
    if ($LASTEXITCODE -ne 0) {
        Fail "the source extraction failed"
    }
    Remove-Item $archive -ErrorAction SilentlyContinue
    $SRC = $srcRoot
}

# ── the feature set (the tier + the opt-in backends, or the override) ──
$FEATURES = ${env:CHEETAH_FEATURES}
if (-not $FEATURES) {
    $FEATURES = Detect-Tier
    if (${env:CHEETAH_VULKAN} -eq "1") {
        if ($FEATURES) { $FEATURES = "$FEATURES vulkan" } else { $FEATURES = "vulkan" }
    }
}
$featuresLabel = if ($FEATURES) { $FEATURES } else { "scalar (default)" }
Log "features='${featuresLabel}'"

# ── the build (through vcvars so link.exe + the SDK resolve) ───────────
$cargoArgs = @("build", "--release")
# The explicit triple: the GNU flow's rust-std is the gnu component (the
# host default would silently build for msvc); for msvc installs the flag is
# a no-op restatement.
$cargoArgs += @("--target", $TRIPLE)
if ($FEATURES) {
    $cargoArgs += "--features"
    $cargoArgs += $FEATURES
}
Log "building (cargo $($cargoArgs -join ' ')) — the tiered compile takes a few minutes..."
Push-Location $SRC
& cargo @cargoArgs
$buildExit = $LASTEXITCODE
Pop-Location
if ($buildExit -ne 0) {
    Fail "the build failed (exit ${buildExit})"
}

# ── the install: %LOCALAPPDATA%\cheetah\bin + the user PATH ────────────
$installDir = Join-Path $env:LOCALAPPDATA "cheetah\bin"
New-Item -ItemType Directory -Force -Path $installDir | Out-Null
$exe = Join-Path $SRC "target\${TRIPLE}\release\cheetah.exe"
if (-not (Test-Path $exe)) {
    Fail "the build did not produce cheetah.exe"
}
Copy-Item $exe (Join-Path $installDir "cheetah.exe") -Force

$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (($userPath -split ";") -notcontains $installDir) {
    [Environment]::SetEnvironmentVariable("Path", "$installDir;$userPath", "User")
    Log "added $installDir to the user PATH (new terminals pick it up)"
}

# ── the verification ───────────────────────────────────────────────────
& (Join-Path $installDir "cheetah.exe") --version
if ($LASTEXITCODE -ne 0) {
    Fail "the installed binary did not report its version"
}
$banner = @"

  ✔ Cheetah ${CHEETAH_VERSION} — installed to $installDir
    Start a NEW terminal (the PATH update) and run: cheetah --help
    Get a model:  cheetah init <hf-repo> <dir>
"@
Write-Host $banner
if (${env:CHEETAH_KEEP} -ne "1") {
    Remove-Item -Recurse -Force $WORK -ErrorAction SilentlyContinue
}
