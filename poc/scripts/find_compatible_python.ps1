# Pure-ASCII helper for SETUP-ENGRAM.bat: discovers compatible Python 3.11-3.13
# across py -0p (including vendor PEP-514 tags like Astral\CPython3.12.10), uv,
# and standard Windows user install directories. Prints the best executable path.

$ErrorActionPreference = "SilentlyContinue"
$candidates = New-Object System.Collections.Generic.List[string]

# 1. Scan full `py -0p` output (catches vendor tags like -V:Astral\CPython3.12.10)
try {
    $py0p = & py -0p 2>$null
    foreach ($line in $py0p) {
        if ($line -match '([A-Za-z]:\\.+?python(?:\d+(?:\.\d+)?)?\.exe)\s*$') {
            $candidates.Add($Matches[1].Trim().Trim('"'))
        }
    }
} catch {}

# 2. Check `uv python find ">=3.11,<3.14"`
try {
    $uvExe = (& uv python find ">=3.11,<3.14" 2>$null | Select-Object -First 1)
    if ($uvExe) {
        $candidates.Add($uvExe.Trim().Trim('"'))
    }
} catch {}

# 3. Check standard uv & PythonCore user directories
$patterns = @()
if ($env:APPDATA) {
    $patterns += (Join-Path $env:APPDATA "uv\python\cpython-3.1[123]*\python.exe")
}
if ($env:LOCALAPPDATA) {
    $patterns += (Join-Path $env:LOCALAPPDATA "Programs\Python\Python31[123]\python.exe")
}
foreach ($pat in $patterns) {
    foreach ($f in (Get-Item -Path $pat -ErrorAction SilentlyContinue)) {
        $candidates.Add($f.FullName)
    }
}

$verified = @()
$seen = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
foreach ($exe in $candidates) {
    if (-not $exe -or -not $seen.Add($exe)) { continue }
    if (-not (Test-Path -LiteralPath $exe)) { continue }
    try {
        $probe = (& $exe -c "import sys, struct; print('{}.{}.{}|{}'.format(sys.version_info[0], sys.version_info[1], sys.version_info[2], struct.calcsize('P')*8))" 2>$null | Select-Object -First 1)
        if ($probe -match '^3\.(11|12|13)\.(\d+)\|(\d+)$') {
            $minor = [int]$Matches[1]
            $micro = [int]$Matches[2]
            $bits  = [int]$Matches[3]
            $minorRank = if ($minor -eq 12) { 0 } elseif ($minor -eq 11) { 1 } else { 2 }
            $archRank  = if ($bits -ge 64) { 0 } else { 1 }
            $verified += [pscustomobject]@{
                ArchRank  = $archRank
                MinorRank = $minorRank
                NegMicro  = -$micro
                Path      = $exe
            }
        }
    } catch {}
}

if ($verified.Count -gt 0) {
    $best = $verified | Sort-Object ArchRank, MinorRank, NegMicro, Path | Select-Object -First 1
    Write-Output $best.Path
    exit 0
}
exit 1
