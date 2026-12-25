<#
.SYNOPSIS
Start or close the portable Lily recorder or record one walk or turn at Roundtable Hold.
.DESCRIPTION
Use only while alone at the Hold with menus closed. Keep the game in front
for walk/turn. Losing focus or pressing Pause aborts the movement. This
script never switches focus. OBS stays open for subsequent takes.
-InputOnly checks the same live solo session and runs only the movement.
Use with a separate window-only capture. Never starts OBS in this mode.
.EXAMPLE
./src/record_roundtable.ps1 -GamePid 18508 -Action prepare
.EXAMPLE
./src/record_roundtable.ps1 -GamePid 18508 -Action walk
.EXAMPLE
./src/record_roundtable.ps1 -Action close
#>
[CmdletBinding()]
param(
    [ValidateRange(1, 2147483647)][int]$GamePid,
    [Parameter(Mandatory)][ValidateSet('prepare', 'walk', 'turn', 'idle', 'close', 'jump', 'compare', 'sprint', 'leap', 'dash', 'runjump', 'returnpath', 'approach', 'east', 'bounce', 'shuttle', 'stride', 'ready', 'menu', 'front', 'back', 'across', 'previous', 'next', 'left', 'right', 'down', 'up', 'confirm', 'cancel', 'acceptF')][string]$Action,
    [ValidateSet('Lily','Daniya')][string]$Character='Lily',
    [switch]$InputOnly
)

$ErrorActionPreference = 'Stop'
$Action = $Action.ToLowerInvariant()
$projectRoot = Split-Path -Parent $PSScriptRoot
$tempRoot = Join-Path $projectRoot 'temp'
$signals = Join-Path $tempRoot 'obs-signals'
$recordings = Join-Path $tempRoot 'lily-recordings'
$obsExe = Join-Path $tempRoot 'obs-lily\bin\64bit\obs64.exe'
$ahkExe = 'C:\Program Files\AutoHotkey\v2\AutoHotkey64.exe'
$ahkScript = Join-Path $PSScriptRoot 'roundtable.ahk'
$runtime = 'E:\NRChimi\Launcher\App\Data\Runtime\Native'

function Assert-LilySession {
    $build = Get-Content -LiteralPath (Join-Path $projectRoot 'dist\dynamic\build.json') -Encoding UTF8 -Raw | ConvertFrom-Json
    $model = $build.model
    $skins = @($build.heroSkinIds)
    if ("$model" -notmatch '^790[0-9]$' -or $build.skin -cne "Lily-$model" -or $skins.Count -ne 10) {
        throw 'Invalid Lily build or missing hero IDs.'
    }
    for ($i = 0; $i -lt $skins.Count; $i++) {
        if ([string]$skins[$i] -cne [string](1720001 + [int]$model - 7900 + 100*$i)) {
            throw 'Unexpected Lily hero ID in build.json.'
        }
    }
    $nodes=403
    if ($Character -eq 'Daniya') {
        $skins=@(0..9 | ForEach-Object {1710080+100*$_})
        $nodes=363
    }
    $games = @(Get-Process -Name nightreign -ErrorAction SilentlyContinue)
    if ($games.Count -ne 1 -or $games[0].Id -ne $GamePid) {
        throw "Expected one running nightreign.exe with PID $GamePid."
    }
    $since = $games[0].StartTime.ToUniversalTime()
    $wardrobe = Join-Path $runtime "WardrobePanel\logs\WardrobePanel-$GamePid.log"
    $pose = Get-Item -LiteralPath (Join-Path $runtime "SponsorPose\NR-PoseRetarget-$GamePid.log")
    # WardrobePanel emits ISO UTC status every 10 s. PoseRetarget samples
    # roughly once per second. Read the latest state before checking values.
    $sync = Get-Content -LiteralPath $wardrobe -Tail 160 -Encoding UTF8 |
        Where-Object { $_ -match '\bSYNC_STATE\b' } | Select-Object -Last 1
    if (!$sync -or $sync -notmatch '(?:^|\s)members=0(?:\s|$)') {
        throw "No confirmed solo session for PID $GamePid (expected members=0)."
    }
    $stamp = [DateTimeOffset]::Parse(($sync -split '\s+')[0]).UtcDateTime
    $now = [DateTime]::UtcNow
    if ($stamp -lt $since -or $stamp -lt $now.AddSeconds(-25) -or $stamp -gt $now.AddSeconds(1) -or
        $pose.LastWriteTimeUtc -lt $since -or $pose.LastWriteTimeUtc -lt $now.AddSeconds(-6)) {
        throw "Stale WardrobePanel or PoseRetarget data for PID $GamePid."
    }
    $local = $actor = $null
    foreach ($line in (Get-Content -LiteralPath $pose.FullName -Tail 160 -Encoding UTF8)) {
        # Never pair a fresh actor with a physics sample from an earlier outfit.
        if ($line -match '^(?:\d+\s+)?(START |UNBIND |BIND .*\brole=local\b|SKIN_HOLD .*\breason=parts_detached\b)') {
            $local = $actor = $null
        } elseif ($line -match '^(?:\d+\s+)?ACTOR\s+role=local\s') {
            $local = $line
        } elseif ($line -match '^(?:\d+\s+)?SECONDARY_ACTOR\s') {
            $actor = $line
        }
    }
    if (!$local -or $local -notmatch '\bskin=([0-9]{7})\b' -or [int]$Matches[1] -notin $skins) {
        throw "No current local $Character skin for PID $GamePid."
    }
    $skin = $Matches[1]
    if ($local -notmatch '\bowner=([0-9A-F]+)\b') { throw 'Missing local owner.' }
    $owner = $Matches[1]
    if (!$actor -or $actor -notmatch "\bowner=$owner\b" -or $actor -notmatch "\bskin=$skin\b" -or
        $actor -notmatch "\bowned=$nodes\b" -or $actor -notmatch '\bactive_mask=1\b' -or $actor -notmatch '\bbody_enabled=1\b') {
        throw "Latest secondary actor for PID $GamePid is not active $Character (skin=$skin owned=$nodes)."
    }
}

function Wait-LilySignal([string]$Name, [long]$Since, [int]$Seconds) {
    $watch = [Diagnostics.Stopwatch]::StartNew()
    $path = Join-Path $signals $Name
    $failed = Join-Path $signals 'failed'
    do {
        if ($recorder.HasExited) { throw 'Portable OBS exited unexpectedly.' }
        if ($Name -eq 'started' -and (Test-Path -LiteralPath $failed)) {
            throw "OBS capture failed. $(Get-Content -LiteralPath $failed -Raw)"
        }
        if (Test-Path -LiteralPath $path) {
            $value = Get-Content -LiteralPath $path -Raw
            if ($value -match '^\d+\s*$' -and [long]$value -ge $Since -and
                [long]$value -le [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() + 1) {
                return [long]$value
            }
        }
        Start-Sleep -Milliseconds 50
    } while ($watch.Elapsed.TotalSeconds -lt $Seconds)
    throw "Timed out waiting for the portable OBS '$Name' signal."
}

function Send-LilyRequest([string]$Command) {
    # Publish a complete ASCII line between Lua's 150 ms polls.
    $pending = Join-Path $signals "request-$PID.tmp"
    [IO.File]::WriteAllText($pending, $Command + [Environment]::NewLine, [Text.Encoding]::ASCII)
    Move-Item -LiteralPath $pending -Destination (Join-Path $signals 'request') -Force
}

$null = New-Item -ItemType Directory -Path $tempRoot -Force
$lockPath = Join-Path $tempRoot 'obs-lily-record.lock'
$lock = [IO.File]::Open($lockPath, 'OpenOrCreate', 'ReadWrite', 'None')
try {
    if ($Action -eq 'close') {
        $owned = @(Get-Process -Name obs64 -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $obsExe })
        if (!$owned.Count) { return }
        if ($owned.Count -ne 1) { throw 'Ambiguous portable recorder PID.' }
        $recorder = $owned[0]
        $null = Wait-LilySignal 'ready' ([DateTimeOffset]$recorder.StartTime).ToUnixTimeSeconds() 2
        $begin = Get-Item -LiteralPath (Join-Path $signals 'started') -ErrorAction SilentlyContinue
        $end = Get-Item -LiteralPath (Join-Path $signals 'stopped') -ErrorAction SilentlyContinue
        if ((Test-Path -LiteralPath (Join-Path $signals 'request')) -or
            ($begin -and (!$end -or $end.LastWriteTimeUtc -lt $begin.LastWriteTimeUtc))) {
            throw 'A recording or request is pending.'
        }
        if (!$recorder.HasExited) {
            & taskkill.exe /PID $recorder.Id
            if ($LASTEXITCODE -ne 0 -or !$recorder.WaitForExit(8000)) {
                throw 'Portable OBS did not exit cleanly.'
            }
        }
        return
    }
    if (!$GamePid) { throw 'Supply -GamePid for prepare, walk or turn.' }
    Assert-LilySession
    if ($InputOnly) {
        if ($Action -eq 'prepare') {throw 'No recorder in input-only mode.'}
        $beginTime = [DateTime]::UtcNow
        $motion = Start-Process -FilePath $ahkExe -ArgumentList @('/ErrorStdOut', ('"{0}"' -f $ahkScript), $GamePid, $Action) -WindowStyle Hidden -PassThru -Wait
        if ($motion.ExitCode -ne 0) {throw "Action aborted (AHK exit $($motion.ExitCode))."}
        $trace = Get-ChildItem -LiteralPath $tempRoot -File -Filter "roundtable-$GamePid-$Action-*.tsv" |
            Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
        if (!$trace -or $trace.LastWriteTimeUtc -lt $beginTime -or
            (Get-Content -LiteralPath $trace.FullName -Tail 1) -notmatch '\scomplete$') {
            throw 'Missing completion record.'
        }
        Assert-LilySession
        Write-Output $trace.Name
        return
    }
    if ($Action -in @('ready','menu','previous','next','left','right','down','up','confirm','cancel','acceptF')) {throw 'Only supported with -InputOnly.'}
    $running = @(Get-Process -Name obs64 -ErrorAction SilentlyContinue)
    if (!$running.Count) {
        & python -B -X utf8 (Join-Path $PSScriptRoot 'obs_lily.py') $GamePid
        if ($LASTEXITCODE -ne 0) { throw 'Portable OBS configuration failed.' }
        $recorder = Start-Process -FilePath $obsExe -WorkingDirectory (Split-Path -Parent $obsExe) -WindowStyle Hidden -PassThru -ArgumentList @(
            '--portable', '--only-bundled-plugins', '--disable-updater', '--profile', 'Lily', '--collection', 'Lily'
        )
    } elseif ($running.Count -eq 1 -and $running[0].Path -eq $obsExe) {
        $recorder = $running[0]
    } else {
        throw 'Another OBS instance is running. Only the isolated Lily recorder is supported.'
    }
    $launched = ([DateTimeOffset]$recorder.StartTime).ToUnixTimeSeconds()
    $null = Wait-LilySignal 'ready' $launched 30
    if ($Action -eq 'prepare') {
        Write-Output "Portable OBS ready (PID $($recorder.Id))."
        return
    }

    $startedPath = Join-Path $signals 'started'
    $stoppedPath = Join-Path $signals 'stopped'
    if ((Test-Path -LiteralPath (Join-Path $signals 'request')) -or
        ((Test-Path -LiteralPath $startedPath) -and (!(Test-Path -LiteralPath $stoppedPath) -or
            (Get-Item -LiteralPath $stoppedPath).LastWriteTimeUtc -lt (Get-Item -LiteralPath $startedPath).LastWriteTimeUtc))) {
        throw 'A previous recording or request is still pending.'
    }
    foreach ($name in 'failed','size','started','stopped') {
        $path = Join-Path $signals $name
        if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path }
    }
    $existing = @(Get-ChildItem -LiteralPath $recordings -File -Filter 'Lily-*.mkv' | Select-Object -ExpandProperty FullName)
    Assert-LilySession
    $ready=Start-Process -FilePath $ahkExe -ArgumentList @('/ErrorStdOut', ('"{0}"' -f $ahkScript), $GamePid, 'ready') -WindowStyle Hidden -PassThru -Wait
    if ($ready.ExitCode -ne 0) {throw 'Game must be in front for display capture.'}
    $requestTime = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
    Send-LilyRequest 'start'
    try {
        $started = Wait-LilySignal 'started' $requestTime 10
        Start-Sleep -Milliseconds 550
        Assert-LilySession
        if (Test-Path -LiteralPath $stoppedPath) { throw 'OBS stopped before movement.' }
        $motion = Start-Process -FilePath $ahkExe -ArgumentList @('/ErrorStdOut', ('"{0}"' -f $ahkScript), $GamePid, $Action) -WindowStyle Hidden -PassThru -Wait
        if ($motion.ExitCode -ne 0) { throw "Movement was aborted (AHK exit $($motion.ExitCode))." }
        $trace = Get-ChildItem -LiteralPath $tempRoot -File -Filter "roundtable-$GamePid-$Action-*.tsv" |
            Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
        if (!$trace -or $trace.LastWriteTimeUtc -lt [DateTimeOffset]::FromUnixTimeSeconds($started).UtcDateTime -or
            (Get-Content -LiteralPath $trace.FullName -Tail 1) -notmatch '\scomplete$') {
            throw 'The AHK action did not produce a fresh completion record.'
        }
        Start-Sleep -Milliseconds 1200
        if (Test-Path -LiteralPath $stoppedPath) { throw 'OBS stopped before the take was complete.' }
    } finally {
        if (!$recorder.HasExited -and !(Test-Path -LiteralPath $stoppedPath)) {
            Send-LilyRequest 'stop'
            if (Test-Path -LiteralPath $startedPath) { $null = Wait-LilySignal 'stopped' $requestTime 10 }
        }
    }
    $takes = @(Get-ChildItem -LiteralPath $recordings -File -Filter 'Lily-*.mkv' |
        Where-Object { $_.FullName -notin $existing -and $_.Length -gt 0 })
    if ($takes.Count -ne 1) { throw 'Expected exactly one new portable OBS recording.' }
    [PSCustomObject]@{ Action = $Action; GamePid = $GamePid; Recording = $takes[0].FullName; Trace = $trace.FullName }
} finally {
    $lock.Dispose()
}
